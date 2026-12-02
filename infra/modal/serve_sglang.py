"""Cloud entry point reserved for the Modal runtime."""

from singlish.utils.run import run_stage


if __name__ == "__main__":
    run_stage("Serve an SGLang checkpoint on Modal")
