# Local AI Assistant 

A desktop AI chatbot built with **Python**, **Tkinter**, **LangChain**, and **LangGraph**, powered by a local **`llama3.2:3b`** model via **Ollama**. It features time-aware startup greetings, mood-reactive avatar expressions, a settings modal, and tool calling for date/special-day awareness and local document Q&A (RAG).

> **Note:** All inference runs locally through Ollama, and chat history stays in memory for the current session only—clearing automatically when you close the app.

---
<img width="350" height="350" alt="intro" src="https://github.com/user-attachments/assets/37ff5fc7-d3cf-4993-a2ba-f2096effe80a" />


## Key Features

### 1. Time-Aware Startup Greeting
- Tracks when you last opened the app using a local **JSON** state file.
- Generates an opening greeting from the AI whose tone adapts to how much time has passed since your previous session (for example, acknowledging a quick return vs a long absence).

### 2. Mood-Reactive Avatar Expressions
- Displays a visual avatar in the Tkinter UI with three expression states:
  - **Neutral**
  - **Thinking**
  - **Happy**
- Automatically switches the avatar image based on keywords/mood in the AI's response and activity state.

### 3. LangGraph Tool Calling
- **`date` tool:** Checks the current date and identifies special occasions such as **Christmas** or custom configured **user/AI birthdays**.
- **`search_docs` tool (RAG):** Lets you load a local **`.pdf`**, **`.txt`**, or **`.md`** file (image-only/scanned PDFs without text and standalone image files are not supported) and query its contents during chat.

### 4. Settings Window & Session Memory
- **Settings dialog** lets you customize:
  - Initial / system prompt
  - User name
  - User birthday
  - AI birthday
  - Avatar images (neutral,thinking,happy)
- **Session-only history:** Conversation turns persist while the window is open and reset on exit.

  <img width="300" height="300" alt="IMG_1576" src="https://github.com/user-attachments/assets/67a7e5fa-01f8-4020-8ba8-83f1b2201011" />


---
## Graph Structure
<img width="350" height="350" alt="graph" src="https://github.com/user-attachments/assets/fca2984b-9d4d-4f71-9094-6e33ed579c89" />


## Tech Stack

- **Language & GUI:** Python, Tkinter (with Pillow to display avatar images)
- **Agent & Orchestration:** LangChain, LangGraph
- **Local LLM Runtime:** Ollama (`llama3.2:3b`) 
- **State Storage:** JSON file for last-opened timestamp / app state; in-memory session history

---
## Model Choices

- **ollama model:** llama3.2:3b was chosen because of VRAM limit on GPU and it has tool calling capability compared to other models like gemma3:4b which lacks tool call capability or qwen3:4b which requires more space on GPU

---
## Testing

- **Greeting tests:** (test 2 times each to see variation in greetings)
  
  -short time
<img width="350" height="350" alt="short_time_greeting2" src="https://github.com/user-attachments/assets/ca0702af-db99-47a3-9fb1-4985657acdfc" />
<img width="350" height="350" alt="short_time_greeting1" src="https://github.com/user-attachments/assets/555e55c7-4018-4195-9a09-34796bb25395" />


  -long time

  <img width="350" height="350" alt="long_time_greeting1" src="https://github.com/user-attachments/assets/6a8c32d6-697d-457e-b33d-c27844770971" />
  <img width="350" height="350" alt="long_time_greeting2" src="https://github.com/user-attachments/assets/8adcd0a6-1ec4-427d-8ee3-3fe5f5e4edcc" />


  
-**Avatar transition tests:**


https://github.com/user-attachments/assets/57e871e0-447b-4fa4-ae72-53b666ccc970


- **Tool tests:**
  
   -date tool (test on birthdays)
  
      AI's birthday                                      User's birthday                                     
  <img width="350" height="350" alt="ai_bd" src="https://github.com/user-attachments/assets/111187b8-501e-4a65-a6e1-f3d6c8cdf71a" />
  <img width="350" height="350" alt="user_bd" src="https://github.com/user-attachments/assets/41ab9e34-2f4a-47b2-9c62-beb6e4ead8f1" />

      Normal day
  <img width="350" height="350" alt="general_date" src="https://github.com/user-attachments/assets/07bdfec0-7e12-4d36-ab52-8880031054cf" />


   -search_docs tool
  
  <img width="350" height="350" alt="rag" src="https://github.com/user-attachments/assets/cf4cad48-ee26-4de7-9c70-1fdf2e018965" />



## Project Structure

```text
.
├── chat_app.py                  # Main application (Tkinter UI, LangGraph workflow, tools, JSON state)
├── assets/                 # sample avatar images (neutral, thinking, happy) ,prompt
├── test/                   # sample document for rag test+answers      
├── requirements.txt
└── README.md
```

---

## Prerequisites

1. **Python 3.10+** installed.
2. **Ollama** installed and running locally (`ollama serve` or the Ollama desktop app).
3. Pull the `llama3.2:3b` model:
   ```bash
   ollama pull llama3.2:3b
   ```
4. Pull the `nomic-embed-text` model (embeddings model): 
   ```bash
   ollama pull nomic-embed-text
   ```

---

## Installation & Setup

1. Clone the repository:
   ```bash
   git clone https://github.com/ultimate-penguin/Local-AI-Assistant.git

   cd Local-AI-Assistant
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirement.txt
   ```

4. Run the application:
   ```bash
   python chat_app.py
   ```

---

## How to Use

1. **Launch:** Open `chat_app.py` to read the time-aware greeting generated from your last JSON timestamp. (Initial launch will shows an error in chat box because JSON files are not created yet, fill out the information in setting window. close the program and relaunch.)
2. **Configure:** Open the **Settings** window to set your name, initial prompt, user birthday,AI birthday, and upload avatar images.
3. **Attach a Document (Optional):** Load a `.pdf`, `.txt`, or `.md` file so the AI can use `search_docs` to answer questions grounded in your document.
4. **Chat:** Send messages and watch the avatar respond to the AI's mood and `date` / `search_docs` tool calls. Closing the app clears the active chat session.
**notes:** wait for AI response first at the start of every session, never type prompt before that.
---

## Limitations & Future Improvements

- **Session-only chat history:** Past conversations are not saved after exiting; adding optional export or persistent threads is a natural next step.
- **Text-based RAG inputs:** Currently supports `.pdf`, `.txt`, and `.md` rather than image inputs.
- **Keyword mood detection:** The Avatar transitions rely on keyword triggers in AI replies which sometimes could result in no transitions throughout conversations depending on the initial prompt and character given to the agent. A better AI model could be used to generate more varying tones or a machine learning model could be used for mood detection instead of relying on keywords detection.

