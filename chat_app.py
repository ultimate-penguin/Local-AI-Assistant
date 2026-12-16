from pathlib import Path
import json
import random
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from datetime import datetime
from PIL import Image, ImageOps, ImageTk
from langchain_ollama.llms import OllamaLLM
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage, HumanMessage,BaseMessage,SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages
from typing_extensions import Annotated, TypedDict
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid
from pypdf import PdfReader
BASE_DIR = Path(__file__).parent          # folder containing this script
IMAGE_FILES = [
    "Neutral_Face_Emoji_large.webp",
    "Thinking_Face_Emoji.webp",
    "happy.jpg",
]
IMAGE_SIZE = (400, 400)                   # size of the picture area
SETTINGS_FILE = BASE_DIR / "settings.json"
SESSION_FILE = BASE_DIR / "session_history.json"
TIME_FILE = BASE_DIR / "timestamp.json"
DEFAULT_USER_BD = "01-03"
DEFAULT_AI_BD = "01-04"
BIRTHDAYS = {"user": (1, 3), "ai": (1, 4)}   # read by the date tool

model = ChatOllama(
    model="llama3.2:3b",
    num_ctx=4096,        # keeps the cache small enough to stay 100% on GPU
    temperature=1.2,       # more vary response
    num_predict=400,     # caps runaway generation
    keep_alive="30m",    # stays loaded between messages
)

db_location = "./chrome_langchain_db"

def parse_md(text: str):
    """Parse 'MM-DD' into (month, day). Returns None if empty or invalid."""
    text = (text or "").strip()
    if not text:
        return None
    try:
        # A leap year is used so that 02-29 is accepted
        dt = datetime.strptime(f"2000-{text}", "%Y-%m-%d")
    except ValueError:
        return None
    return (dt.month, dt.day)

def set_birthdays(user_text: str, ai_text: str):
    """Store birthdays for the date tool, falling back to the defaults."""
    BIRTHDAYS["user"] = parse_md(user_text) or parse_md(DEFAULT_USER_BD)
    BIRTHDAYS["ai"] = parse_md(ai_text) or parse_md(DEFAULT_AI_BD)
def load_photo(path):
    """Fit a picture into IMAGE_SIZE. A missing file gives a grey box."""
    if path.exists():
        image = Image.open(path).convert("RGBA")
    else:
        image = Image.new("RGBA", IMAGE_SIZE, (210, 210, 210, 255))
    # pad() keeps the proportions and makes every picture the same size
    return ImageTk.PhotoImage(ImageOps.pad(image, IMAGE_SIZE, color=(0, 0, 0, 0)))

# ---------- LangGraph setup (outside MainWindow) ----------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    system_prompt: str
@tool
def date():
    """This function gives current date and time. It also tells if the date is a special holiday. Use this when user asks about date or time"""
    now = datetime.now()
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    
    holidays = {(12, 25): "Christmas", (1, 1): "New Year",
                (10, 31): "Halloween"}
    holidays.setdefault(BIRTHDAYS["user"], []).append("the USER's birthday (not yours)")
    holidays.setdefault(BIRTHDAYS["ai"], []).append("the AI character's own birthday (it is YOUR birthday, not the user's)")

    names = holidays.get((now.month, now.day))
    return f"{stamp} (today is {' and '.join(names)})" if names else stamp
@tool
def search_docs(query: str) -> str:
    """Search the document the user uploaded. Call this ONLY when the user
    asks about the content of their file, PDF or document."""
    results = doc_store.search(query)
    if results is None:
        return "No document has been uploaded yet."
    return "\n\n".join(d.page_content for d in results)

tools = [date,search_docs]
def build_agent_graph(on_special_action=None):
   
    model_with_tools=model.bind_tools(tools)


    def llm_node(state: AgentState):
        response=model_with_tools.invoke([SystemMessage(content=state["system_prompt"])] + state["messages"])
        return {"messages": [response]}
       

    def router(state: AgentState) -> str:
        last_message = state["messages"][-1]
        if not last_message.tool_calls:
            return "special_node"
        else:
            return "tool_call"
       
    tools_node = ToolNode(tools=tools)

    def special_node(state: AgentState):
        last_msg = state["messages"][-1]
        llm_text = last_msg.content if hasattr(last_msg, "content") else str(last_msg)
        if on_special_action:
            on_special_action(llm_text)
        return {}

    graph = StateGraph(AgentState)
    graph.add_node("llm_node", llm_node)
    graph.add_node("tools_node", tools_node)
    graph.add_node("special_node", special_node)

    graph.add_edge(START, "llm_node")
    graph.add_conditional_edges(
        "llm_node",
        router,
        {
            "tool_call": "tools_node",
            "special_node": "special_node",
        },
    )
    graph.add_edge("tools_node", "llm_node")
    graph.add_edge("special_node", END)

    return graph.compile()



class DocStore:
    """Holds ONE document in an in-memory vector index."""
    def __init__(self):
        self.embeddings = OllamaEmbeddings(model="nomic-embed-text")
        self.splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        self.vectorstore = None
        self.name = None
        self.lock = threading.Lock()

    def _read(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="ignore")

    def load(self, file_path) -> int:
        path = Path(file_path)
        text = self._read(path).strip()
        if not text:
            raise ValueError("no readable text found (scanned PDFs need OCR)")
        chunks = self.splitter.create_documents([text], metadatas=[{"source": path.name}])

        # Build the new index first; unique name avoids clashing with the old one
        store = Chroma(
            collection_name=f"docs_{uuid.uuid4().hex}",
            persist_directory=db_location,
            embedding_function=self.embeddings,
        )
        store.add_documents(chunks)

        with self.lock:
            old = self.vectorstore
            self.vectorstore = store
            self.name = path.name
        if old is not None:
            old.delete_collection()
        return len(chunks)

    def clear(self):
        with self.lock:
            if self.vectorstore is not None:
                self.vectorstore.delete_collection()
            self.vectorstore = None
            self.name = None

    def search(self, query: str, k: int = 3):
        with self.lock:
            if self.vectorstore is None:
                return None
            return self.vectorstore.similarity_search(query, k=k)


doc_store = DocStore()

class MainWindow:
    def __init__(self, master):
        self.master = master
        self.session_messages = []
        self._clear_session_file()  # safety reset in case of a previous ungraceful exit
        self.master.protocol("WM_DELETE_WINDOW", self.on_close)

        # Current settings (saved ones if there are any, otherwise defaults)
        saved = self.load_settings()
        self.initial_prompt = saved.get("initial_prompt", "")
        self.user_name = saved.get("user_name", "")
        self.user_bd = saved.get("user_bd", "")
        self.ai_bd = saved.get("ai_bd", "")
        set_birthdays(self.user_bd, self.ai_bd)
        images = saved.get("images", IMAGE_FILES)
        self.image_paths = [BASE_DIR / name for name in images]
        self.photos = [load_photo(path) for path in self.image_paths]
        self.image_index = 0
        self.setting_window = None
        # Compile LangGraph once for this window
        self.agent_graph = build_agent_graph(on_special_action=self.schedule_special_gui_update)
       

        # ---------- Menu ----------
        menubar = tk.Menu(master)
        filemenu = tk.Menu(menubar, tearoff=0)
        filemenu.add_command(label="Setting", command=self.setting)
        menubar.add_cascade(label="Menu", menu=filemenu)
        master.config(menu=menubar)

        mainframe = tk.Frame(master)
        mainframe.pack(padx=10, pady=10, fill="both", expand=True)
        mainframe.grid_columnconfigure(0, weight=1)
        mainframe.grid_rowconfigure(1, weight=1)

        tk.Label(mainframe, text="AI agent", font=("Arial", 18)).grid(
            row=0, column=0, columnspan=2, pady=5
        )

        # ---------- LEFT: chat history ----------
        chat_frame = tk.Frame(mainframe)
        chat_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 10))

        scrollbar = tk.Scrollbar(chat_frame)
        scrollbar.pack(side="right", fill="y")
        self.chat_history = tk.Text(
            chat_frame, width=35, height=20, font=("Arial", 13), wrap="word",
            yscrollcommand=scrollbar.set, state="disabled",
        )
        self.chat_history.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.chat_history.yview)

        # ---------- RIGHT: image, input box, buttons ----------
        right_frame = tk.Frame(mainframe)
        right_frame.grid(row=1, column=1, sticky="n")

        self.image_label = tk.Label(right_frame, image=self.photos[0])
        self.image_label.pack()

        self.input_box = tk.Text(
            right_frame, width=1, height=3, font=("Arial", 14), wrap="word"
        )
        self.input_box.pack(fill="x", pady=(10, 6))
        self.input_box.bind("<Return>", self._on_send_event)
        self.input_box.focus_set()

        button_row = tk.Frame(right_frame)
        button_row.pack(fill="x")
        tk.Button(button_row, text="Switch", command=self.switch_image).pack(side="left")
        self.upload_btn = tk.Button(button_row, text="Upload", command=self.upload_doc)
        self.upload_btn.pack(side="left", padx=(6, 0))
        self.status_label = tk.Label(
                                        right_frame, text=self._docs_summary(), anchor="w", justify="left",
                                        fg="gray", wraplength=IMAGE_SIZE[0],
                                    )
        self.status_label.pack(fill="x", pady=(6, 0))
        self.send_btn = tk.Button(button_row, text="Send", command=self.send_message)
        self.send_btn.pack(side="right")
    
        # Run one-time startup greeting shortly after window opens
        self.master.after(150, self._start_greeting)
    # ---------- Startup greeting (outside LangGraph) ----------
    def _build_system_prompt(self) -> str:
        system_prompt = self.initial_prompt
        if self.user_name:
            system_prompt += f"\nAddress the user as {self.user_name}."
        return system_prompt.strip()

    def greeting(self, system_prompt: str) -> str:
       
        log=json.loads(TIME_FILE.read_text(encoding="utf-8"))
        # Parse directly without specifying format codes
        dt = datetime.fromisoformat(log["last_exit"])

            
        month_prev = dt.month  
        day_prev = dt.day      
        hour_prev = dt.hour
        now = datetime.now()
            
        month = now.month  
        day = now.day 
        hour = now.hour
        timepass="moderate"
        if month!=month_prev:
            timepass="very long"
        elif day-day_prev>=14:
            timepass="long"
        elif day==day_prev:
            timepass="short"
        else:
            timepass="moderate"
        
            


            
        template="""
                    You are an AI assistant roleplaying as this character: {system_prompt}.
                    You can feel how much time passes since last session so generate an appropiate short greeting; for example,
                    if it's been too long , generated a greeting that sounds very annoyed.
                    if it's been long , generate the greeting  that sounds mildly bored.
                    if it's been moderate, generate a neutral greeting
                    if it's been short, generate a greeting that sounds happy (Do not say it's been very long,says something like 
                    it's good to see you back this quickly). 
                    This is how you feel about the passage of time since the last session : {timepass} 


                 """
        prompt = ChatPromptTemplate.from_template(template)
        chain = prompt|model
        reply = chain.invoke({"system_prompt": system_prompt,"timepass":timepass})
        return reply.content if hasattr(reply, "content") else str(reply)
        

    def _start_greeting(self):
        system_prompt = self._build_system_prompt()
        threading.Thread(
            target=self._worker_greeting,
            args=(system_prompt,),
            daemon=True,
        ).start()

    def _worker_greeting(self, system_prompt: str):
        try:
            text = self.greeting(system_prompt)
        except Exception as exc:
            text = f"[Greeting error: {exc}]"
        self.master.after(0, self._on_llm_reply, text)
    def schedule_special_gui_update(self, llm_text: str):
        # Hop back onto the main GUI thread before touching tkinter widgets
        self.master.after(0, self._apply_special_gui_update, llm_text)


    def _apply_special_gui_update(self, llm_text: str):
        #simple emotion detection
        emotion = "neutral"
        idx=0
        llm_text = llm_text.lower()
        if any(word in llm_text for word in ["yay", "great", "awesome","glad","hahaha","amazing"]) and any(word in llm_text for word in ["think", "hmm","come to think of it","hold on"]):
                    emotion = "mixed"
                    idx = random.choice([1,2])
        elif any(word in llm_text for word in ["yay", "great", "awesome","glad","hahaha","amazing"]):
            emotion = "happy"
            idx = random.choice([0,2])
        elif any(word in llm_text for word in ["think", "hmm","come to think of it","hold on"]):
            emotion = "thinking"
            idx = random.choice([0,1])
        else:
            emotion="neutral"
            idx=0
        
        self.image_index = idx
        self.image_label.config(image=self.photos[self.image_index])
        

    def switch_image(self):
        self.image_index = (self.image_index + 1) % len(self.photos)
        self.image_label.config(image=self.photos[self.image_index])
    def _docs_summary(self) -> str:
            return f"Document: {doc_store.name}" if doc_store.name else "Document: none uploaded"
    
    def upload_doc(self):
            path = filedialog.askopenfilename(
                        parent=self.master,
                        title="Select a document",
                        filetypes=[("Documents", "*.txt *.md *.pdf")],
                    )
            if not path:
                return
            self.upload_btn.config(state="disabled")
            self.status_label.config(text=f"Indexing {Path(path).name}...")
            threading.Thread(target=self._worker_index, args=(path,), daemon=True).start()
    
    def _worker_index(self, path):
            error = None
            try:
                doc_store.load(path)
            except Exception as exc:
                error = f"{Path(path).name}: {exc}"
            self.master.after(0, self._on_index_done, error)
    
    def _on_index_done(self, error):
            self.upload_btn.config(state="normal")
            self.status_label.config(text=self._docs_summary())
            if error:
                messagebox.showerror("Upload failed", error, parent=self.master)

    # ---------- Saving and loading ----------
    def load_settings(self):
        try:
            return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):      # no file yet, or it is damaged
            return {}

    def save_settings(self):
        images = []
        for path in self.image_paths:
            try:                           # short form for files in this folder
                images.append(str(path.relative_to(BASE_DIR)))
            except ValueError:             # file is somewhere else
                images.append(str(path))
        data = {
            "initial_prompt": self.initial_prompt,
            "user_name": self.user_name,
            "user_bd"  : self.user_bd,
            "ai_bd": self.ai_bd,
            "images": images,
        }
        try:
            SETTINGS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except OSError as exc:
            messagebox.showerror("Could not save settings", str(exc))

    # ---------- Settings window ----------
    def setting(self):
        # If it is already open, just bring it to the front
        if self.setting_window and self.setting_window.winfo_exists():
            self.setting_window.lift()
            return

        # No fixed geometry: the window grows to fit all its widgets
        win = self.setting_window = tk.Toplevel(self.master)
        win.title("Settings")
        win.resizable(False, False)
        win.transient(self.master)

        # Choices are held here and only applied when OK is pressed
        self.pending_paths = list(self.image_paths)

        body = tk.Frame(win, padx=15, pady=15)
        body.pack(fill="both", expand=True)

        prompt_frame = tk.LabelFrame(body, text="Initial prompt", padx=8, pady=8)
        prompt_frame.pack(fill="x")
        self.prompt_box = tk.Text(
            prompt_frame, width=45, height=5, font=("Arial", 12), wrap="word"
        )
        self.prompt_box.insert("1.0", self.initial_prompt)
        self.prompt_box.pack(fill="x")

        name_frame = tk.LabelFrame(body, text="Your name", padx=8, pady=8)
        name_frame.pack(fill="x", pady=10)
        self.name_entry = tk.Entry(name_frame, font=("Arial", 12))
        self.name_entry.insert(0, self.user_name)
        self.name_entry.pack(fill="x")
        bd_frame = tk.LabelFrame(body, text="Your birthday (MM-DD, default 01-03)", padx=8, pady=8)
        bd_frame.pack(fill="x", pady=(0, 10))
        self.bd_entry = tk.Entry(bd_frame, font=("Arial", 12))
        self.bd_entry.insert(0, self.user_bd)
        self.bd_entry.pack(fill="x")

        ai_bd_frame = tk.LabelFrame(body, text="Character's birthday (MM-DD, default 01-04)", padx=8, pady=8)
        ai_bd_frame.pack(fill="x", pady=(0, 10))
        self.ai_bd_entry = tk.Entry(ai_bd_frame, font=("Arial", 12))
        self.ai_bd_entry.insert(0, self.ai_bd)
        self.ai_bd_entry.pack(fill="x")

        image_frame = tk.LabelFrame(body, text="Images", padx=8, pady=8)
        image_frame.pack(fill="x")
        image_frame.grid_columnconfigure(1, weight=1)

        self.file_labels = []
        for i, path in enumerate(self.pending_paths):
            tk.Label(image_frame, text=f"Image {i + 1}").grid(row=i, column=0, sticky="w")
            label = tk.Label(image_frame, text=self._short_name(path), anchor="w", width=28)
            label.grid(row=i, column=1, sticky="ew", padx=8)
            tk.Button(
                image_frame, text="Upload",
                command=lambda index=i: self.upload_file(index),
            ).grid(row=i, column=2, pady=3)
            self.file_labels.append(label)

        buttons = tk.Frame(body)
        buttons.pack(anchor="e", pady=(12, 0))
        tk.Button(buttons, text="OK", width=8, command=self.apply_settings).pack(side="left", padx=5)
        tk.Button(buttons, text="Close", width=8, command=win.destroy).pack(side="left")

    def _short_name(self, path):
        name = path.name
        return name if len(name) <= 28 else name[:12] + "..." + name[-13:]

    def upload_file(self, index):
        file_path = filedialog.askopenfilename(
            parent=self.setting_window,
            title=f"Select image {index + 1}",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.gif *.webp")],
        )
        if file_path:                      # empty if the user cancelled
            self.pending_paths[index] = Path(file_path)
            self.file_labels[index].config(text=self._short_name(Path(file_path)))

    def apply_settings(self):
        try:
            photos = [load_photo(path) for path in self.pending_paths]
        except OSError as exc:
            messagebox.showerror("Image error", str(exc), parent=self.setting_window)
            return

        user_bd = self.bd_entry.get().strip()
        ai_bd = self.ai_bd_entry.get().strip()
        for label, value in (("Your birthday", user_bd), ("Character's birthday", ai_bd)):
            if value and parse_md(value) is None:
                messagebox.showerror(
                    "Birthday error",
                    f"{label}: use MM-DD, e.g. 12-25.",
                    parent=self.setting_window,
                )
                return
        

        self.initial_prompt = self.prompt_box.get("1.0", "end-1c").strip()
        self.user_name = self.name_entry.get().strip()
        self.user_bd = user_bd
        self.ai_bd = ai_bd
        set_birthdays(self.user_bd, self.ai_bd)
        self.image_paths = list(self.pending_paths)
        self.photos = photos
        self.image_label.config(image=self.photos[self.image_index])
        self.save_settings()
        self.setting_window.destroy()
    #-----------message history---
    def _clear_session_file(self):
        try:
            SESSION_FILE.unlink(missing_ok=True)
        except OSError:
            pass

    def _save_session_history(self):
        try:
            SESSION_FILE.write_text(
                json.dumps(self.session_messages, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except OSError:
            pass
    #---manage timelog
    def _timelog_file(self):
        exit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        try:
            TIME_FILE.write_text(
                json.dumps({"last_exit": exit_time}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
    


    def on_close(self):
        self._clear_session_file()
        self._timelog_file()
        doc_store.clear()
        
        self.master.destroy()

    # ---------- Chat ----------
    def _on_send_event(self, event):
        if event.state & 0x0001:           # Shift+Enter: normal new line
            return None
        self.send_message()
        return "break"

    def _append_chat(self, speaker: str, message: str, role: str):
        self.chat_history.config(state="normal")
        self.chat_history.insert("end", f"{speaker}: {message}\n\n")
        self.chat_history.see("end")
        self.chat_history.config(state="disabled")
        self.session_messages.append({
            "role": role,
            "speaker": speaker,
            "content": message,
        })
        self._save_session_history()

    def send_message(self):
        if str(self.send_btn["state"]) == "disabled":   # still waiting
            return
        prompt = self.input_box.get("1.0", "end-1c").strip()
        if not prompt:
            return

        self.input_box.delete("1.0", "end")
        self._append_chat(self.user_name or "You", prompt,role="user")
        self.send_btn.config(state="disabled")

        system_prompt = self.initial_prompt
        if self.user_name:
            system_prompt += f"\nAddress the user as {self.user_name}."
        

        threading.Thread(
            target=self._worker_call_llm,
            args=(prompt, system_prompt.strip()),
            daemon=True,
        ).start()

    def _worker_call_llm(self, prompt: str, system_prompt: str):
        try:
            history_snapshot = list(self.session_messages[:-1])
            reply = self.call_llm(prompt, system_prompt,history_snapshot)
        except Exception as exc:
            reply = f"[Error: {exc}]"
        self.master.after(0, self._on_llm_reply, reply)

    def _on_llm_reply(self, reply: str):
        self._append_chat("Assistant", reply,role="assistant")
        self.send_btn.config(state="normal")
        self.input_box.focus_set()

    def call_llm(self, prompt: str, system_prompt: str,history: list[dict]) -> str:
        lc_messages = [
            HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
            for m in history
        ] + [HumanMessage(content=prompt)]
        result = self.agent_graph.invoke({"messages": lc_messages, "system_prompt": system_prompt})
        return result["messages"][-1].content
        
       
        
       
       


root = tk.Tk()
root.title("AI agent")
window = MainWindow(root)
root.mainloop()