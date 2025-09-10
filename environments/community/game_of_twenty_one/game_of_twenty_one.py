import json
import logging
import random
import os
from typing import Dict, List, Optional, Tuple

from atroposlib.envs.base import APIServerConfig, BaseEnv, BaseEnvConfig, ScoredDataItem
from atroposlib.type_definitions import Item, Message
from atroposlib.utils.tokenize_for_trainer import tokenize_for_trainer
from atroposlib.utils.tool_call_parser import parse_tool_call

import openai
logger = logging.getLogger(__name__)


class TwentyOneGameConfig(BaseEnvConfig):
    """
    Configuration for the Twenty-One game environment.
    """
    
    max_questions: int = 21
    max_guesses: int = 3
    eval_episodes: int = 50
    dataset_path: str = "game_objects.json"
    eval_dataset_path: str = "game_objects_eval.json"

class TwentyOneGame(BaseEnv):
    name = "twenty_one_game"
    env_config_cls = TwentyOneGameConfig

    def __init__(
        self,
        config: TwentyOneGameConfig,
        server_configs: List[APIServerConfig],
        slurm: bool = True,
        testing: bool = False,
    ):
        super().__init__(config, server_configs, slurm, testing)
        self.config: TwentyOneGameConfig = config
        self.server_configs = server_configs
        self.episode_outcomes_buffer: List[float] = []
        self.eval_metrics_custom: List[Tuple[str, float]] = []
        self.game_objects: List[Dict] = []
        self.eval_game_objects: List[Dict] = []
        self.iter = 0
        # Define the tools/functions the LLM can call
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "ask_question",
                    "description": "Ask a yes/no question about the object",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "A yes/no question about the object"}
                        },
                        "required": ["question"],
                    },
                },
            },
            {
                "type": "function", 
                "function": {
                    "name": "make_guess",
                    "description": "Make a guess about what the object is",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "guess": {"type": "string", "description": "Your guess about what the object is"}
                        },
                        "required": ["guess"],
                    },
                },
            }
        ]

        tools_json = json.dumps(self.tools)
        self.system_prompt = (
            "You are playing a guessing game! I'm thinking of an object and you need to figure out what it is.\n\n"
            "Rules:\n"
            f"- You can ask up to {self.config.max_questions} yes/no questions\n"
            f"- You can make up to {self.config.max_guesses} guesses at any time\n"
            "- The game ends when you guess correctly, run out of questions, or run out of guesses\n"
            "- Try to be strategic with your questions to narrow down the possibilities\n\n"
            f"<tools>\n{tools_json}\n</tools>\n\n"
            "Use the ask_question function to ask yes/no questions, or make_guess to guess the object.\n"
            "Format your function calls like this:\n"
            '<tool_call>\n{"arguments": {"question": "Is it alive?"}, "name": "ask_question"}\n</tool_call>\n'
            "or\n"
            '<tool_call>\n{"arguments": {"guess": "apple"}, "name": "make_guess"}\n</tool_call>\n'
        )

    @classmethod
    def config_init(cls) -> Tuple[TwentyOneGameConfig, List[APIServerConfig]]:
        env_config = TwentyOneGameConfig(
            tokenizer_name="Qwen/Qwen2.5-1.5B-Instruct",
            group_size=8,
            use_wandb=True,
            rollout_server_url="http://localhost:8000",
            max_token_length=2048,
            wandb_name=cls.name,
            steps_per_eval=50,
            max_questions=21,
            max_guesses=3,
            eval_episodes=50,
        )
        server_configs = [
            APIServerConfig(
                model_name="gpt-5-nano",
                base_url="https://api.openai.com/v1",
                api_key=os.environ.get("OPENAI_API_KEY"),
                num_requests_for_eval=128,
            ),
        ]
        return env_config, server_configs

    def _load_game_objects(self):
        """Load the dataset of objects to guess"""
        dataset_path = os.path.join(
            os.path.dirname(__file__), 
            self.config.dataset_path
        )
        if self.config.eval_dataset_path:
            eval_dataset_path = os.path.join(
                os.path.dirname(__file__), 
                self.config.eval_dataset_path
            )
        with open(dataset_path, 'r') as f:
            self.game_objects = json.load(f)
        with open(eval_dataset_path, 'r') as f:
            self.eval_game_objects = json.load(f)
        logger.info(f"Loaded {len(self.game_objects)} game objects from {dataset_path}")

    def _answer_question_with_openai(self, question: str, target_object: Dict) -> str:
        """Use OpenAI to answer yes/no questions about the object"""
        prompt = (
            f"You are answering questions about the object: {target_object['object']}\n"
            f"Description: {target_object['description']}\n"
            f"Question: {question}\n"
            f"Answer only 'Yes' or 'No' based on whether the question is true about this object. Do not output anything else."
        )
        
        openai_response = openai.chat.completions.create(
            model=self.server_configs[0].model_name,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2,
        )
        return openai_response.choices[0].message.content.strip()

    def _parse_action_from_llm(self, llm_response: str) -> Tuple[Optional[str], Optional[str]]:
        """Parse the action from LLM response"""
        if not llm_response:
            logger.warning("Empty LLM response")
            return None, None

        parsed_name, parsed_args, is_error = parse_tool_call(
            llm_response, self.tools, ["tool_call"]
        )

        if is_error:
            logger.warning(f"Failed to parse tool call: {parsed_name}")
            return None, None

        if parsed_name == "ask_question":
            question = parsed_args.get("question", "").strip()
            return "question", question
        elif parsed_name == "make_guess":
            guess = parsed_args.get("guess", "").strip()
            return "guess", guess
        else:
            logger.warning(f"Unknown action: {parsed_name}")
            return None, None

    async def collect_trajectory(
        self, item: Item
    ) -> Tuple[Optional[ScoredDataItem], List[Item]]:
        """Collect a single game trajectory"""
        target_object = item["target_object"]
        messages: List[Message] = [{"role": "system", "content": self.system_prompt}]
        
        questions_asked = 0
        guesses_made = 0
        game_won = False
        game_reward = 0.0

        # Start the game
        initial_message = (
            f"Let's play! I'm thinking of an object. "
            f"You have {self.config.max_questions} questions and {self.config.max_guesses} guesses. "
            f"What would you like to ask or guess?"
        )
        messages.append({"role": "user", "content": initial_message})

        async with self.server.dedicated_server() as server:
            while (questions_asked < self.config.max_questions and 
                   guesses_made < self.config.max_guesses and 
                   not game_won):
                
                # Check token length
                if (len(self.tokenizer.apply_chat_template(messages, tokenize=False)) 
                    > self.config.max_token_length - 100):
                    logger.warning("Max token length reached, ending game")
                    break

                try:
                    # Get LLM response
                    chat_completions = await server.chat_completion(
                        messages=messages,
                        n=1,
                        max_tokens=512,
                        temperature=0.7,
                    )
                    llm_response = chat_completions.choices[0].message.content.strip()
                    logger.info(f"LLM Response: {llm_response}")
                    
                except Exception as e:
                    logger.error(f"LLM API error: {e}")
                    break

                messages.append({"role": "assistant", "content": llm_response})

                # Parse the action
                action_type, action_content = self._parse_action_from_llm(llm_response)
                
                if action_type == "question" and action_content:
                    questions_asked += 1
                    answer = self._answer_question_with_openai(action_content, target_object)
                    
                    response_message = (
                        f"Question {questions_asked}: {action_content}\n"
                        f"Answer: {answer}\n"
                        f"Questions remaining: {self.config.max_questions - questions_asked}\n"
                        f"Guesses remaining: {self.config.max_guesses - guesses_made}"
                    )
                    messages.append({"role": "user", "content": response_message})
                    
                elif action_type == "guess" and action_content:
                    guesses_made += 1
                    ### Check using OpenAI
                    checking_prompt = (
                        f"You are checking if the guess is correct. The guess is {action_content} and the object is {target_object['object']}. \n"
                        f"Answer only 'Yes' or 'No' based on whether the guess is correct or not. Do not output anything else."
                    )
                    openai_response = openai.chat.completions.create(
                        model=self.server_configs[0].model_name,
                        messages=[{"role": "user", "content": checking_prompt}],
                        max_tokens=2,
                    )
                    correct_guess = openai_response.choices[0].message.content.strip()
                    correct_guess = correct_guess.lower().strip() == "yes"
                    
                    if correct_guess:
                        game_won = True
                        game_reward = 1.0
                        response_message = f"Correct! The object was indeed '{target_object['object']}'. You won!"
                    else:
                        remaining_guesses = self.config.max_guesses - guesses_made
                        if remaining_guesses > 0:
                            response_message = (
                                f"Incorrect! '{action_content}' is not the object I'm thinking of.\n"
                                f"Guesses remaining: {remaining_guesses}\n"
                                f"Questions remaining: {self.config.max_questions - questions_asked}"
                            )
                        else:
                            response_message = (
                                f"Incorrect! '{action_content}' is not the object I'm thinking of.\n"
                                f"Game Over! The object was '{target_object['object']}'."
                            )
                            game_reward = 0.0
                    
                    messages.append({"role": "user", "content": response_message})
                    
                else:
                    # Invalid action
                    error_message = (
                        "I don't understand that action. Please use ask_question to ask a yes/no question "
                        "or make_guess to guess the object."
                    )
                    messages.append({"role": "user", "content": error_message})

        # Calculate final reward
        if not game_won and game_reward == 0.0:
            # Game ended without winning - small penalty
            game_reward = -0.1

        self.episode_outcomes_buffer.append(game_reward)

        # Tokenize for training
        tokenization_result = tokenize_for_trainer(
            tokenizer=self.tokenizer, 
            chat=messages, 
            train_on_all_assistant_turns=True
        )

        scored_data_item = ScoredDataItem(
            messages=messages if self.config.include_messages else None,
            tokens=tokenization_result["tokens"],
            masks=tokenization_result["masks"],
            scores=game_reward,
        )
        
        return scored_data_item, []

    async def get_next_item(self) -> Item:
        """Get the next game item (random object from dataset)"""
        if not self.game_objects:
            self._load_game_objects()
        self.iter += 1

        target_object = self.game_objects[self.iter % len(self.game_objects)]
        return {"target_object": target_object}
    async def get_next_eval_item(self) -> Item:
        """Get the next evaluation item (random object from evaluation dataset)"""
        if not self.eval_game_objects:
            self._load_game_objects()
        self.iter_eval += 1
        target_object = self.eval_game_objects[self.iter_eval % len(self.eval_game_objects)]
        return {"target_object": target_object}
    async def setup(self):
        """Setup the environment"""
        logger.info(f"Setting up {self.name} environment")
        self._load_game_objects()
        self.iter = 0
        self.iter_eval = 0
    async def evaluate(self, *args, **kwargs):
        """Run evaluation episodes"""
        logger.info(f"Starting evaluation with {self.config.eval_episodes} episodes")
        self.iter_eval = 0
        wins = 0
        losses = 0
        eval_outcomes: List[float] = []

        for i in range(self.config.eval_episodes):
            item = await self.get_next_eval_item()
            scored_item_tuple = await self.collect_trajectory(item)
            
            if scored_item_tuple and scored_item_tuple[0]:
                outcome = scored_item_tuple[0].scores
                eval_outcomes.append(outcome)
                if outcome > 0.5:  # Won
                    wins += 1
                else:
                    losses += 1
            else:
                logger.warning(f"Evaluation episode {i+1} failed")

        if eval_outcomes:
            win_rate = wins / len(eval_outcomes)
            avg_reward = sum(eval_outcomes) / len(eval_outcomes)
            
            self.eval_metrics_custom = [
                (f"{self.name}_eval/win_rate", win_rate),
                (f"{self.name}_eval/avg_reward", avg_reward),
                (f"{self.name}_eval/num_completed_episodes", len(eval_outcomes)),
            ]
            
            logger.info(f"Evaluation completed. Win rate: {win_rate:.2f}, Avg reward: {avg_reward:.2f}")

    async def wandb_log(self, wandb_metrics: Optional[Dict[str, float]] = None):
        """Log metrics to WandB"""
        if wandb_metrics is None:
            wandb_metrics = {}

        if self.episode_outcomes_buffer:
            avg_reward = sum(self.episode_outcomes_buffer) / len(self.episode_outcomes_buffer)
            wins = sum(1 for r in self.episode_outcomes_buffer if r > 0.5)
            wandb_metrics[f"{self.name}_train/avg_reward"] = avg_reward
            wandb_metrics[f"{self.name}_train/win_count"] = wins
            wandb_metrics[f"{self.name}_train/total_episodes"] = len(self.episode_outcomes_buffer)

        self.episode_outcomes_buffer = []

        for key, value in self.eval_metrics_custom:
            wandb_metrics[key] = value
        self.eval_metrics_custom = []

        await super().wandb_log(wandb_metrics)


if __name__ == "__main__":
    TwentyOneGame.cli()
