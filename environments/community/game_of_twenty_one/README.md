# Twenty-One Game Environment

A guessing game environment where an LLM tries to identify a mystery object by asking yes/no questions, similar to the classic "20 Questions" game.

## Game Rules

- The environment iterates through the objects in the dataset.
- The LLM can ask up to **21 yes/no questions** about the object
- The questions are answered using OpenAI ChatCompletion API
- The LLM can make up to **3 guesses** in a single trajectory
- The game ends when:
  - The LLM guesses correctly (reward: +1.0)
  - The LLM runs out of questions or guesses (reward: -0.1)
  - The maximum token length is reached

## Dataset

The environment uses a JSON file (`game_objects.json`) containing 10 objects by default:
- apple, car, cat, book, bicycle, tree, computer, pizza, ocean, guitar

The evaluation dataset is a JSON file (`game_objects_eval.json`) containing 10 objects by default:
- orange, telivision, pasta, horse, football, laptop, mouse, newspaper, phone, dog

Each object has a name and description for the question-answering system.

## Configuration

Key configuration options in `TwentyOneGameConfig`:
- `max_questions`: Maximum yes/no questions allowed (default: 21)
- `max_guesses`: Maximum guesses allowed (default: 3)
- `eval_episodes`: Number of episodes for evaluation (default: 50)
- `dataset_path`: Path to the JSON dataset file (default: "game_objects.json")

## Usage

```bash
# Start the environment
python game_of_twenty_one.py serve --openai.api_key YOUR_OPENAI_API_KEY

# Run in process mode for testing
python game_of_twenty_one.py process --openai.api_key YOUR_OPENAI_API_KEY

# Evaluate the environment
python game_of_twenty_one.py evaluate --openai.api_key YOUR_OPENAI_API_KEY
```

## LLM Interface

The LLM interacts using two function calls:

1. **ask_question**: Ask a yes/no question
   ```json
   {"arguments": {"question": "Is it alive?"}, "name": "ask_question"}
   ```

2. **make_guess**: Make a guess about the object
   ```json
   {"arguments": {"guess": "apple"}, "name": "make_guess"}
   ```

## Reward Function

- **+1.0**: Correct guess
- **-0.1**: Game ended without correct guess (ran out of questions/guesses)

## Metrics

- Win rate (percentage of games won)
- Average reward per episode
- Number of completed episodes

