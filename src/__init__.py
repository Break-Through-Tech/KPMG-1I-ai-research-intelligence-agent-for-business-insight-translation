from dotenv import load_dotenv

# The API, make agent and the scripts all import src first, so .env applies to each of them.
# Variables already set in the environment (e.g. GitHub Actions secrets) take precedence.
load_dotenv()
