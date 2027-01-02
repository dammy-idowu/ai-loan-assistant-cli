# main.py

import sys
from typing import Optional, Dict, Any                                    # for type hinting the current_case variable and user input
from dotenv import load_dotenv                                            # load environment variables from .env file

# Load environment variables
load_dotenv()

# Import local modules
from src.validation import (
    CASE_FIELDS,                                                          # collection of field names, prompt labels and types for user input
    SAMPLE_RAW_CASE,                                                      # sample case for testing the assistant 
    validate_and_prepare_case,                                            # function to validate and prepare user input for model training pipeline
)

from src.agent import run_assistant_turn                                  # function to handle user input and return assistant response and tool used


# Build loan assistant architecture using OOP
class LoanAssistantCLI:
    """Terminal application managing the user session and active loan case."""

    def __init__(self) -> None:
        # Session state lives directly on the instance
        self.current_case: Optional[Dict[str, Any]] = None                # holds the currently active applicant case in memory (None if no case is loaded)
        self.is_running: bool = True                                      # ensures current session is active and the loop continues until user exits

        # Map slash commands cleanly to class methods
        self.commands = {                                                 # terminal app features for user interaction
            "/sample": self.load_sample_case,                             # agent can still generate applicant input from text prompt, but this command loads a pre-defined sample case for testing
            "/case": self.enter_new_case,
            "/view": self.display_case,
            "/clear": self.clear_case,
            "/help": self.print_banner,
            "/exit": self.exit_app,
            "exit": self.exit_app,
            "quit": self.exit_app,
        }

    def print_banner(self) -> None:                                       # prints the app welcome banner and available commands to the terminal
        print("=" * 65)
        print("  GROUP 5 ACCESS BANK AI-POWERED LOAN ASSISTANT")
        print("=" * 65)
        print("Commands:")
        print("  /sample  - Load the built-in sample applicant case")
        print("  /case    - Enter or replace the current applicant case")
        print("  /view    - View the currently active case in memory")
        print("  /clear   - Clear the current case from memory")
        print("  /help    - Show commands again")
        print("  /exit    - Exit the assistant")
        print("\nOr type any question (personal loan/risk assessment/finance-related) or request for the Loan Assistant to predict your loan eligibility status.")
        print("-" * 120)

    def display_case(self) -> None:                                               # defines the app behaviour for displaying current applicant case in memory
        if self.current_case is None:
            print("\n[Active Case]: None (No case currently loaded)\n")
            return

        print("\n[Active Case]:")
        for key, val in self.current_case.items():
            print(f"  - {key}: {val}")
        print()

    def clear_case(self) -> None:                                                 # for clearing current applicant case from active case, and resetting self.current_case to None
        self.current_case = None
        print("\n[Cleared] Active case removed from memory.\n")
    
    def load_sample_case(self) -> None:                                          # As referenced in the Challenge brief to be created as sample for Loan Assistant prediction testing, this function loads the pre-defined sample case `SAMPLE_RAW_CASE`into memory and displays it to the user
        is_valid, validated_case, message = validate_and_prepare_case(SAMPLE_RAW_CASE)
        if is_valid and validated_case is not None:
            self.current_case = validated_case
            print(f"\n[Sample Loaded] {message}")
            self.display_case()
        else:
            print(f"\n[Error] Sample case failed validation: {message}\n")

    def enter_new_case(self) -> None:
        """
        Collects 6 raw values from the user and validates them.
        If invalid or cancelled, self.current_case remains untouched.
        """
        print("\n--- Enter Loan Applicant Case (type 'cancel' at any field name to abort) ---")
        raw_inputs: Dict[str, Any] = {}                                               # user input is not directly passed to self.current_case

        for field_name, prompt_label, _ in CASE_FIELDS:
            user_val = input(f"  {prompt_label}: ").strip()
            if user_val.lower() == "cancel":                                          # cancelled input handling: if user types 'cancel', the function exits and keeps the previous case as active case in memory
                print("\n[Cancelled] Kept previous active case unchanged.\n")
                return
            raw_inputs[field_name] = user_val

        is_valid, validated_case, message = validate_and_prepare_case(raw_inputs)     # user inputs is passed for validation, and returned as validated_case, along with a boolean is_valid and a message string for user feedback

        if is_valid and validated_case is not None:
            self.current_case = validated_case                                        # if validation passes, the validated_case is stored in self.current_case and displayed to the user
            print(f"\n[Success] {message}")
            self.display_case()
        else:
            print(f"\n[Validation Error] {message}")
            print("[State Preserved] Your previous active case was NOT overwritten.\n")

    def handle_chat(self, user_input: str) -> None:
        """Outputs agent responses."""
        try:
            reply, tool_used = run_assistant_turn(user_input, self.current_case)
            print(f"\nAssistant > {reply}")                                           # prints the assistant's response to the user
            print(f"[Tool Executed]: {tool_used}\n")                                  # prints specific tool used by the assistant to generate the response (if any)
        except Exception as e:
            print(f"\n[Service Error] Something went wrong while processing your request: {e}")
            print("[State Preserved] Your active case is still safe in memory.\n")

    def exit_app(self) -> None:                                                       # defines the behaviour for exiting the app
        print("Exiting Access Bank Loan Assistant. Goodbye!")
        self.is_running = False

    def run(self) -> None:                                                            # defines the main event loop to run the terminal application, continuously prompting the user for input until they exit
        """Starts the main terminal event loop."""
        self.print_banner()

        while self.is_running:
            try:
                user_input = input("User > ").strip()
            except (KeyboardInterrupt, EOFError):
                print()
                self.exit_app()
                break

            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in self.commands:                                                  # if the user input matches a command in self.commands, the corresponding method is called
                self.commands[cmd]()
            else:
                self.handle_chat(user_input)                                          # call the agent to handle the user input and return a response and the tool used


if __name__ == "__main__":
    app = LoanAssistantCLI()
    app.run()
