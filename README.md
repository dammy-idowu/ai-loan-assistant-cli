## Loan Assistant Terminal App<br>
A command-line interface (CLI) AI assistant that helps users navigate salary advance loan acquisitions and predicts loan eligibility. Powered by local document retrieval (RAG) and a custom machine learning classifier, the assistant answers policy questions, evaluates fictional applicant scenarios, and transparently logs which underlying tool executed for every response.<br>


## Git Workflow & Branching<br>

Both `dev` and `main` are protected branches (*no direct pushes are allowed*). Every change goes through a two-stage Pull Request (PR) pipeline before reaching final CLI app launch (`main`):<br>

branch pull request flow
feature-name (Member code contribution) ──(PR)──▶️ dev (Integration & QA) ──(PR)──▶️ main (Production Launch)<br>


### Branch Roles
* *`main`*: Production-ready code. Represents the live, final launch state.<br>
* *`dev`*: Active integration branch where features are combined, tested, and verified before pushed to `main`.<br>
* *`feature-name`*: Short-lived working branches created off dev for individual tasks.<br>

### Step-by-Step Team Member Contribution Flow<br>
1. *Sync with `dev` and create a feature branch:*
   bash
   git checkout dev
   git pull origin dev
   git checkout -b feature-name<br>
   
2. *Commit and push your feature branch:*
   bash
   git commit -m 'Add new feature'
   git push -u origin feature-name<br>
   
4. *Open a PR into dev:* Request a code review and verify that automated checks pass before merging into dev.<br>
5. *Promote dev to main for launch:* Once dev is tested and stable, open a release PR from dev into main for final sign-off and production deployment.<br>



## Project Structure

• ai-loan-assistant-cli/ — Root project directory <br>
	  • data/ — Stores the two local reference documents used for policy and acquisition Q&A<br>
		    • salary_advance_policy.pdf — Document covering loan rules, limits, and repayment terms<br>
	    	• loan_acquisition_guide.pdf — Document detailing step-by-step application procedures<br>
	  • models/ — Contains the serialized machine learning artifacts for the team's classifier<br>
	    	• loan_classifier.pkl — Trained model file used for eligibility predictions<br>
	  • src/ — Core application source code<br>
	    	• agent.py — Manages the LLM assistant, intent routing, and conversation memory<br>
        • validation.py — validates the user input into the loan terminal app<br>
	    	• tools.py — Defines the document search tool and the ML classifier wrapper<br>
	  • main.py — Application entry point to launch the terminal assistant<br>
	  • .env — Environment variables and API keys<br>
	  • requirements.txt — List of Python dependencies<br>
	  • README.md — Project documentation<br>
