## What does this Pull Request add?
<!-- One or two sentences in plain English explaining your new skill. -->


## Skill name and file
<!-- e.g. Alex Focus Coach - skills/alex_study_timer_skill.py -->


## Example messages that trigger it
- 
- 

## How I tested it
- [ ] Hot-reloaded via `/api/skills/reload` and confirmed it shows at `http://localhost:5000/api/skills`
- [ ] Tested live in the browser at `http://localhost:5000` and saw `[SKILLS] Routing message to capability:` in `docker logs`
- [ ] `docker exec zoe-brain-core python3 test_skills.py` (or `python3 test_skills.py`) passes (`OK`)

## Checklist
- [ ] This PR goes into `main` (`base: main <- compare: feature/<your-name>-<skill>`)
- [ ] My branch is named `feature/<your-name>-<skill>`
- [ ] I did NOT edit core files (`zoe_server.py`, `zoe_wilsonian_brain.py`, `skill_manager.py`, `skills/base_skill.py`, `docker-compose.yml`)
- [ ] No passwords, API keys or personal data in the code
