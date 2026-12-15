# Z.O.E Student Handbook — Extending Zoe's Skills with Docker & GitHub

Welcome! In this project, you will teach **Z.O.E** (our talking AI assistant with a live 3D avatar) new capabilities called **skills** — without having to install Python, CUDA, Ubuntu, or any heavy AI packages by hand.

Everything Zoe needs runs inside **Docker** containers on your computer, while you write your own Python skill file locally and submit it to GitHub using a safe branch workflow.

---

## 1. Tools You Use (Plain-English Guide)

Before running any commands, here is what each piece of software is, what it does, and why we use it:

| Tool | What it is & what it does | Why we use it |
| :--- | :--- | :--- |
| **Docker Desktop** | A container runner that runs pre-built software bundles ("containers") safely isolated from your Windows setup. | Runs Zoe's brain, voice, web page, and 3D avatar automatically with zero manual library installs. |
| **WSL2** *(Windows Subsystem for Linux)* | A built-in Windows feature that lets Windows run Linux containers cleanly under the hood. | Docker Desktop uses WSL2 automatically on Windows so AI tools run smoothly. *(Docker handles this for you.)* |
| **NVIDIA GPU Driver** | The system driver that lets Windows and Docker talk to your NVIDIA graphics card. | Gives the 3D avatar (`avtr1-full`) access to GPU graphics hardware for smooth real-time animation. |
| **Git** | A version-control tool that tracks every edit you make to code files like snapshots ("commits"). | Lets you create your own safe workspace ("branch"), save progress, and combine everyone's work without overwriting files. |
| **GitHub** | A website that hosts the shared class repository (`tdog9237/Z.O.E`) and manages reviews. | Keeps the official `main` copy safe while students submit new skills on branches via **Pull Requests**. |
| **Python** | The programming language Zoe's skills are written in. | Easy-to-read language used to write small, modular skill files (`*_skill.py`). Python is already included inside Zoe's Docker container. |
| **PowerShell / Terminal** | Windows command window where you type commands (`git`, `docker`, etc.). | Lets you download the repo, start Zoe, check logs, and push your branch. |
| **`curl`** *(or PowerShell `Invoke-RestMethod`)* | A tiny command-line tool that sends a quick web request to a URL (like pressing Send in a browser). | Used to tell Zoe's live server to reload new skills (`POST /api/skills/reload`) without restarting Docker. |
| **Chrome or Edge** | Your web browser. | Opens Zoe's chat interface (`http://localhost:5000`) and handles microphone permissions for voice chat. |

### What you install once on your PC
1. **Docker Desktop** (Windows/Mac) — make sure WSL2 backend is enabled during install.
2. **Latest NVIDIA Game Ready or Studio Driver** (if you have an NVIDIA RTX graphics card — no CUDA Toolkit install needed).
3. **Git** ([git-scm.com](https://git-scm.com/)) and a free **GitHub account**.

---

## 2. Quick Start: Download & Run Z.O.E

Open **PowerShell** (or **Terminal**) and run these three commands:

```powershell
# 1. Download ("clone") the repository from GitHub onto your computer
git clone https://github.com/tdog9237/Z.O.E.git

# 2. Go inside the project folder
cd Z.O.E

# 3. Start Zoe and the 3D Avatar in the background
docker compose up -d
```

> [!NOTE]
> The **very first time** you run `docker compose up -d`, Docker Desktop automatically downloads the pre-built Zoe and Avatar images from Docker Hub. Wait a minute or two for startup to finish (`docker compose ps` shows `healthy`), then open **http://localhost:5000** in Chrome or Edge.

Useful day-to-day commands:
* Check if containers are running: `docker compose ps`
* Stop Zoe when finished: `docker compose down`
* Watch Zoe's live brain logs: `docker logs -f zoe-brain-core`

---

## 3. How GitHub Branches & Merging Work

Think of **`main`** as the **official, locked class version** of Zoe. Nobody pushes unfinished code straight onto `main`. Instead, **each student creates their own branch** (a safe side copy), writes one new skill file, tests it, and opens a **Pull Request (PR)** asking the tutor to review and merge it into `main`.

```mermaid
flowchart LR
    A["1. Clone / Update main"] --> B["2. Create your branch<br/>(feature/alex-study-timer)"]
    B --> C["3. Add skills/alex_study_timer_skill.py<br/>& test live with Zoe"]
    C --> D["4. git commit & git push<br/>(pushes ONLY your branch)"]
    D --> E["5. Open Pull Request on GitHub<br/>(base: main <- compare: your branch)"]
    E --> F["6. Automated tests pass & Tutor merges<br/>into main"]
    F --> G["7. Everyone updates:<br/>git checkout main && git pull"]
```

### The 5 Git rules to remember
1. **`main` is read-only for students:** Always create your own branch before editing anything.
2. **Branch name format:** Use `feature/<your-name>-<skill-name>` (for example: `feature/alex-quiz`).
3. **One new file per student:** Copy `skills/student_template_skill.py` to `skills/<yourname>_<skill>_skill.py`. Because everyone creates a differently named file, students will **not** overwrite each other's work!
4. **Never commit secrets or huge files:** Never put API keys or passwords in `.py` files (use `.env`, which Git ignores automatically).
5. **Do not edit core files:** Leave `zoe_server.py`, `zoe_wilsonian_brain.py`, `skill_manager.py`, `skills/base_skill.py`, and `docker-compose.yml` untouched. GitHub's automated Pull Request check will flag edits to core files.

---

## 4. Step-by-Step: Build Your Own Skill Safely

### Step 1 — Create your own branch off `main`
```powershell
git checkout main
git pull
git checkout -b feature/alex-study-timer
```
*(Replace `alex-study-timer` with your name and skill name.)*

### Step 2 — Copy the template into a new file
```powershell
copy skills\student_template_skill.py skills\alex_study_timer_skill.py
```

### Step 3 — Edit your new skill file
Open `skills/alex_study_timer_skill.py` in your editor (VS Code, PyCharm, Notepad++, etc.). Every skill inherits from `BaseSkill` and needs:
* **`name`**: Short display name shown in Zoe's skill list.
* **`description`**: One-sentence plain-English summary.
* **`triggers`**: List of keywords/phrases that wake up your skill. *(Avoid common single words like `"the"`, `"help"`, or `"what"` so you don't hijack other skills!)*
* **`author`** & **`version`**: Your name/ID and `"1.0.0"`.
* **`can_handle(self, message)`**: Returns `True` if this message is meant for your skill.
* **`execute(self, message, context=None)`**: Runs your code inside a safe `try / except` block and **returns a short, clear text sentence** (no emojis — Zoe speaks this text out loud!).

#### Example: `skills/alex_study_timer_skill.py`
```python
"""
Study Tip & Focus Helper Skill for Z.O.E.
"""

import random
from typing import Any, Dict, Optional
from .base_skill import BaseSkill


class AlexStudyTimerSkill(BaseSkill):
    name = "Alex Focus Coach"
    description = "Gives plain-English Pomodoro focus intervals and quick study tips."
    triggers = ["focus coach", "pomodoro", "study timer", "study tip"]
    author = "Alex Smith (Student ID: 12345678)"
    version = "1.0.0"

    TIPS = [
        "Work in a 25 minute sprint with your phone in another room, then take a 5 minute walk.",
        "Explain the topic out loud in your own words without looking at your notes to spot gaps quickly.",
        "Pick just one concrete problem to finish before checking messages or browser tabs.",
    ]

    def can_handle(self, message: str) -> bool:
        msg = (message or "").lower().strip()
        return any(trigger in msg for trigger in self.triggers)

    def execute(self, message: str, context: Optional[Dict[str, Any]] = None) -> str:
        try:
            user_name = context.get("user_name") if isinstance(context, dict) else None
            prefix = f"Sure thing, {user_name}. " if user_name else "Sure thing. "
            return prefix + random.choice(self.TIPS)
        except Exception as exc:
            return f"Sorry, my focus coach ran into an issue: {exc}"
```

---

## 5. How to Check Your Skill Actually Works with Z.O.E

Do **all 4 checks** before pushing to GitHub! Because your local `skills/` folder is mounted directly inside Docker (`/app/skills`), Zoe reads your file live.

### Check 1 — Hot-reload skills inside Docker
Tell the running Zoe server to rescan `skills/` without restarting the whole container:

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:5000/api/skills/reload
```
*(Or in Bash / Git Bash / Linux/Mac: `curl -X POST http://localhost:5000/api/skills/reload`)*

### Check 2 — Confirm Zoe loaded your skill (zero syntax/import errors)
Open **`http://localhost:5000/api/skills`** in your browser. Your skill's `name`, `author`, `version`, and `triggers` should appear in the JSON list.

If it is **missing**, check Zoe's logs to see the exact Python error line:
```powershell
docker logs --tail 30 zoe-brain-core
```
*(Zoe wraps every skill load in `try / except`, so a typo in your file logs a clear `[SKILLS] Error loading skill file ...` message instead of crashing Zoe.)*

### Check 3 — Test it live in Zoe's Chat & Voice UI
1. Open **`http://localhost:5000`** in Chrome or Edge.
2. Type one of your trigger phrases (e.g. `give me a study tip`) or speak it into the microphone.
3. Verify that Zoe replies with **your skill's exact message** and speaks it with avatar lip-sync.
4. Confirm in `docker logs` that **your skill** answered (not the language model guessing):
   ```powershell
   docker logs --tail 15 zoe-brain-core
   ```
   Look for:
   ```text
   [SKILLS] Routing message to capability: 'Alex Focus Coach'
   ```

### Check 4 — Add a unit test & run `test_skills.py`
Open `test_skills.py` and add a quick test method for your skill (optional if your tutor requires a test method per skill — check your module brief), then run the test suite inside the container (no local Python install needed!):

```powershell
docker exec zoe-brain-core python3 test_skills.py
```
Make sure the last line prints **`OK`**.

---

## 6. Push Your Branch & Merge Back Into `main` (Pull Request)

Once all 4 checks pass:

```powershell
# 1. Check which files you changed (should ONLY be your new file in skills/ and optionally test_skills.py)
git status

# 2. Stage and save ("commit") your file
git add skills/alex_study_timer_skill.py
git commit -m "Add Alex Focus Coach skill"

# 3. Upload ("push") your branch to GitHub
git push -u origin feature/alex-study-timer
```

### Opening the Pull Request on GitHub
1. Visit **https://github.com/tdog9237/Z.O.E** right after pushing — GitHub displays a green **"Compare & pull request"** banner for your new branch. Click it.
2. Double-check the two dropdowns at the top say:
   * **`base: main`** ← **`compare: feature/alex-study-timer`**
3. Fill in the short checklist (what your skill does, trigger words, confirm tests passed) and click **Create pull request**.
4. GitHub automatically runs the **Skill Tests** check. Wait for the **green checkmark**.
5. Your tutor reviews your file and clicks **Merge pull request**. Your skill is now part of **`main`**!

### Getting your classmates' merged skills
Anytime skills are merged into `main`, switch back to `main` and pull the updates:
```powershell
git checkout main
git pull
docker compose restart zoe-brain
```

---

## 7. Quick Troubleshooting

| Problem | Plain-English Cause & Fix |
| :--- | :--- |
| **`http://localhost:5000` won't open** | Wait 60–90 seconds on first boot while Zoe loads her brain checkpoint. Run `docker compose ps` and `docker logs --tail 30 zoe-brain-core`. |
| **My skill isn't listed at `/api/skills`** | Check your filename ends with `_skill.py`, your class inherits from `BaseSkill`, and inspect `docker logs --tail 30 zoe-brain-core` for Python syntax errors. |
| **Zoe's AI answered instead of my skill** | None of your `triggers` matched the message (or `can_handle()` returned `False`). Triggers are checked in lowercase. Reload after saving with `Invoke-RestMethod -Method Post http://localhost:5000/api/skills/reload`. |
| **No avatar video or audio cuts out** | Ensure Docker Desktop is using your NVIDIA GPU (`docker logs --tail 30 avtr1-full`) and click once anywhere on the web page so Chrome/Edge allows audio playback. |
| **`git push` says permission denied** | Make sure you are signed into GitHub in Git / browser, or ask your tutor to add your GitHub username as a collaborator (or fork & open a PR from your fork into `main`). |
