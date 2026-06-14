"""
Training script for 2048 RL using Tinker.

Usage:
    python train.py
    
    # Or with custom settings:
    python train.py --model Qwen/Qwen3-8B-Base --batch-size 16
"""

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import tinker
import torch
import wandb
from dotenv import load_dotenv
from env import Game2048Dataset
from tinker import types
from tqdm import tqdm

load_dotenv()

logger = logging.getLogger(__name__)

@dataclass
class Config:
    # Model settings
    model_name: str = "Qwen/Qwen3-8B"
    lora_rank: int = 32
    
    # Training hyperparameters
    learning_rate: float = 4e-5
    batch_size: int = 4        # Number of different games per iteration
    group_size: int = 4        # Rollouts per game (for GRPO)
    num_iterations: int = 10
    
    # Sampling settings
    max_tokens: int = 50       # Max tokens per action
    temperature: float = 0.7
    
    # Checkpointing
    save_every: int = 5
    log_path: str = "./logs"
    
    # Tinker settings
    base_url: str | None = None  # Use default
    ttl_seconds: int = 604800    # 7 days

    # WandB settings
    wandb_project: str | None = "2048-rl"
    wandb_name: str | None = None      # Auto-generated if None
    wandb_entity: str | None = None    # Your wandb username/team
    wandb_mode: str = "online"         # "online", "offline", or "disabled"


class Logger:
    """Unified logger for console, file, and wandb."""
    
    def __init__(
        self,
        config: Config,
        log_dir: str | Path,
    ):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.log_dir / "metrics.jsonl"
        
        # Initialize wandb
        self.wandb_run = None
        if config.wandb_project and config.wandb_mode != "disabled":
            self.wandb_run = wandb.init(
                project=config.wandb_project,
                name=config.wandb_name,
                entity=config.wandb_entity,
                config=asdict(config),
                mode=config.wandb_mode,
                dir=str(self.log_dir),
            )
    
    def log_metrics(self, metrics: dict, step: int):
        """Log metrics to all destinations."""
        def convert_value(v):
            if hasattr(v, 'item'):  # numpy scalar
                return v.item()
            return v

        metrics = {k: convert_value(v) for k, v in metrics.items()}
        metrics_with_step = {"step": step, **metrics}
        
        logger.info(f"Step {step}: {metrics}")
        
        # File logging (JSONL format)
        with open(self.metrics_file, "a") as f:
            f.write(json.dumps(metrics_with_step) + "\n")
        
        # Wandb logging
        if self.wandb_run:
            wandb.log(metrics, step=step)
    
    def log_artifact(self, name: str, path: str | Path, artifact_type: str = "model"):
        """Log a file as a wandb artifact."""
        if self.wandb_run:
            artifact = wandb.Artifact(name=name, type=artifact_type)
            artifact.add_file(str(path))
            self.wandb_run.log_artifact(artifact)
    
    def log_table(self, name: str, data: list[dict]):
        """Log a table to wandb."""
        if self.wandb_run:
            table = wandb.Table(columns=list(data[0].keys()), data=[list(d.values()) for d in data])
            wandb.log({name: table})
    
    def close(self):
        """Finish wandb run."""
        if self.wandb_run:
            wandb.finish()


@dataclass
class Transition:
    """Single step in a trajectory."""
    observation: tinker.ModelInput
    action_tokens: list[int]
    action_logprobs: list[float]
    reward: float


@dataclass
class RolloutResult:
    """Result from a single rollout including trajectory and game stats."""
    trajectory: list[Transition]
    max_tile: int
    final_score: int
    num_steps: int


async def train(config: Config):
    """Main training loop."""

    ml_logger = Logger(config, log_dir=config.log_path)
    
    try:
        # 1. Setup Tinker clients
        service_client = tinker.ServiceClient(base_url=config.base_url)
        training_client = await service_client.create_lora_training_client_async(
            base_model=config.model_name,
            rank=config.lora_rank,
        )
        
        # 2. Get tokenizer from training client (ensures consistency)
        tokenizer = training_client.get_tokenizer()
        
        # 3. Create dataset
        dataset = Game2048Dataset(
            tokenizer=tokenizer,
            batch_size=config.batch_size,
            group_size=config.group_size,
        )
        
        # 4. Training loop
        for iteration in range(config.num_iterations):
            t_start = time.time()
            metrics = {
                "progress/iteration": iteration,
                "progress/done_frac": (iteration + 1) / config.num_iterations,
                "optim/lr": config.learning_rate,
            }
            
            # 4a. Save weights for sampling
            save_future = await training_client.save_weights_for_sampler_async(
                name=f"{iteration:06d}",
                ttl_seconds=config.ttl_seconds,
            )
            sampling_path = (await save_future.result_async()).path
            sampling_client = service_client.create_sampling_client(
                model_path=sampling_path
            )
            
            # 4b. Collect trajectories
            env_builders = dataset.get_batch(iteration)
            all_datums, batch_metrics = await collect_trajectories(
                sampling_client=sampling_client,
                env_builders=env_builders,
                tokenizer=tokenizer,
                config=config,
            )
            metrics.update(batch_metrics)
            
            # 4c. Training step
            if all_datums:
                fwd_bwd_future = await training_client.forward_backward_async(
                    all_datums,
                    loss_fn="importance_sampling",
                )
                optim_future = await training_client.optim_step_async(
                    types.AdamParams(
                        learning_rate=config.learning_rate,
                        beta1=0.9,
                        beta2=0.95,
                        eps=1e-8,
                    )
                )
                
                await fwd_bwd_future.result_async()
                optim_result = await optim_future.result_async()
                
                if optim_result.metrics:
                    metrics.update(optim_result.metrics)
            
            # 4d. Logging
            metrics["time/total"] = time.time() - t_start
            ml_logger.log_metrics(metrics, step=iteration)
            
            # 4e. Checkpointing
            if iteration > 0 and iteration % config.save_every == 0:
                await training_client.save_state_async(
                    name=f"checkpoint_{iteration:06d}",
                    ttl_seconds=config.ttl_seconds,
                )
        
        # 5. Save final model
        await training_client.save_state_async(
            name="final",
            ttl_seconds=config.ttl_seconds,
        )
        logger.info("Training complete!")
    
    finally:
        ml_logger.close()


async def collect_trajectories(
    sampling_client: tinker.SamplingClient,
    env_builders: list,
    tokenizer,
    config: Config,
) -> tuple[list[types.Datum], dict]:
    """
    Run rollouts and convert to training data.
    
    Returns:
        - List of Datum objects for training
        - Metrics dictionary
    """
    
    all_datums = []
    all_rewards = []
    all_max_tiles = []
    all_scores = []
    all_steps = []
    skipped_groups = 0
    
    for builder in tqdm(env_builders, desc="Collecting trajectories"):
        # Create environment group
        envs = await builder.make_envs()
        
        # Run rollouts for each env in group
        group_results = []
        for env in envs:
            result = await run_single_rollout(
                sampling_client=sampling_client,
                env=env,
                config=config,
            )
            group_results.append(result)
        
        # Compute rewards and GRPO advantages
        rewards = [sum(t.reward for t in r.trajectory) for r in group_results]
        mean_reward = sum(rewards) / len(rewards)
        advantages = [r - mean_reward for r in rewards]
        
        all_rewards.extend(rewards)
        all_max_tiles.extend([r.max_tile for r in group_results])
        all_scores.extend([r.final_score for r in group_results])
        all_steps.extend([r.num_steps for r in group_results])
        
        # Skip if all advantages are zero (no learning signal)
        if all(adv == 0.0 for adv in advantages):
            skipped_groups += 1
            continue
        
        # Convert trajectories to training datums
        for result, advantage in zip(group_results, advantages):
            datums = trajectory_to_datums(result.trajectory, advantage, tokenizer)
            all_datums.extend(datums)
    
    # Compute statistics
    n = len(all_rewards)
    mean_reward = sum(all_rewards) / n if n else 0
    reward_variance = sum((r - mean_reward) ** 2 for r in all_rewards) / n if n else 0
    
    metrics = {
        # Reward statistics
        "reward/mean": mean_reward,
        "reward/max": max(all_rewards) if all_rewards else 0,
        "reward/min": min(all_rewards) if all_rewards else 0,
        "reward/std": reward_variance ** 0.5,
        # Game performance
        "game/max_tile_mean": sum(all_max_tiles) / n if n else 0,
        "game/max_tile_max": max(all_max_tiles) if all_max_tiles else 0,
        "game/score_mean": sum(all_scores) / n if n else 0,
        "game/score_max": max(all_scores) if all_scores else 0,
        "game/steps_mean": sum(all_steps) / n if n else 0,
        # Training stats
        "train/num_datums": len(all_datums),
        "train/num_trajectories": n,
        "train/skipped_groups": skipped_groups,
    }
    
    return all_datums, metrics


async def run_single_rollout(
    sampling_client: tinker.SamplingClient,
    env,
    config: Config,
) -> RolloutResult:
    """Run one episode and collect transitions."""
    
    transitions = []
    observation, stop_condition = await env.initial_observation()
    
    max_tile = 0
    final_score = 0
    num_steps = 0
    
    while True:
        # Sample action from model
        result = await sampling_client.sample_async(
            prompt=observation,
            num_samples=1,
            sampling_params=types.SamplingParams(
                max_tokens=stop_condition.max_tokens,
                stop=stop_condition.stop_strings,
                temperature=config.temperature,
            ),
        )
        sequence = result.sequences[0]
        action_tokens = sequence.tokens
        action_logprobs = sequence.logprobs or [0.0] * len(action_tokens)
        
        # Step environment
        step_result = await env.step(action_tokens)
        print(f"Step {num_steps}: action='{env.tokenizer.decode(action_tokens)}', reward={step_result.reward}")
        num_steps += 1
        
        # Track game stats from metrics
        if "max_tile" in step_result.metrics:
            max_tile = step_result.metrics["max_tile"]
        if "score" in step_result.metrics:
            final_score = step_result.metrics["score"]
        
        # Record transition
        transitions.append(Transition(
            observation=observation,
            action_tokens=action_tokens,
            action_logprobs=action_logprobs,
            reward=step_result.reward,
        ))
        
        if step_result.episode_done:
            break
        
        observation = step_result.next_observation
        stop_condition = step_result.next_stop_condition
    
    return RolloutResult(
        trajectory=transitions,
        max_tile=max_tile,
        final_score=final_score,
        num_steps=num_steps,
    )

def trajectory_to_datums(
    trajectory: list[Transition],
    advantage: float,
    tokenizer,
) -> list[types.Datum]:
    """
    Convert a trajectory to training Datum objects.
    
    Uses the extension property - appends observations and actions
    into a single growing sequence when possible.
    """
    from tinker.types.tensor_data import TensorData
    
    # Build full sequence from trajectory
    all_tokens = []
    all_logprobs = []
    all_advantages = []
    
    for i, transition in enumerate(trajectory):
        # Get observation tokens
        if i == 0:
            ob_tokens = list(transition.observation.to_ints())
        else:
            # For extension property: only add new tokens
            # (In simple case, just use full observation each time)
            ob_tokens = list(transition.observation.to_ints())
        
        ob_len = len(ob_tokens)
        
        # Observation tokens: 0 weight (don't train on these)
        all_tokens.extend(ob_tokens)
        all_logprobs.extend([0.0] * ob_len)
        all_advantages.extend([0.0] * ob_len)
        
        # Action tokens: use advantage as weight
        all_tokens.extend(transition.action_tokens)
        all_logprobs.extend(transition.action_logprobs)
        all_advantages.extend([advantage] * len(transition.action_tokens))
    
    # Create input (shifted right) and targets (shifted left)
    input_tokens = all_tokens[:-1]
    target_tokens = all_tokens[1:]
    logprobs = all_logprobs[1:]
    advantages = all_advantages[1:]
    
    # Build ModelInput
    model_input = tinker.ModelInput.from_ints(tokens=input_tokens)
    
    datum = types.Datum(
        model_input=model_input,
        loss_fn_inputs={
            "target_tokens": TensorData.from_torch(torch.tensor(target_tokens)),
            "logprobs": TensorData.from_torch(torch.tensor(logprobs)),
            "advantages": TensorData.from_torch(torch.tensor(advantages)),
        },
    )
    
    return [datum]

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    
    config = Config()
    asyncio.run(train(config))


if __name__ == "__main__":
    main()