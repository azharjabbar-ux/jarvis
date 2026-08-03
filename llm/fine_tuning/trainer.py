"""Trainer — Fine-tune LLM on personal user behavior"""
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    JARVIS — PERSONAL FINE-TUNING TRAINER                     ║
║                llm/fine_tuning/trainer.py                                    ║
║                                                                              ║
║  Trains a personalized JARVIS model on your behavior and preferences.        ║
║  Supports OpenAI fine-tuning API, HuggingFace PEFT/LoRA, and Axolotl.      ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger("JARVIS.Trainer")


@dataclass
class TrainingConfig:
    """Configuration for a fine-tuning run."""
    base_model: str         = "gpt-4o-mini-2024-07-18"     # OpenAI or HF model ID
    training_file: str      = ""
    validation_file: str    = ""
    n_epochs: int           = 3
    batch_size: int         = 4
    learning_rate: float    = 2e-4
    lora_r: int             = 16
    lora_alpha: int         = 32
    lora_dropout: float     = 0.05
    max_seq_length: int     = 2048
    output_dir: str         = "data/fine_tuning/models"
    suffix: str             = "jarvis-personal"
    method: str             = "openai_api"    # openai_api | lora | full
    use_wandb: bool         = False
    seed: int               = 42


@dataclass
class TrainingJob:
    """A running or completed fine-tuning job."""
    job_id: str
    status: str                         # queued | running | done | failed | cancelled
    base_model: str
    config: TrainingConfig
    started_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    fine_tuned_model: str = ""
    training_loss: Optional[float] = None
    validation_loss: Optional[float] = None
    error: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id, "status": self.status,
            "base_model": self.base_model,
            "fine_tuned_model": self.fine_tuned_model,
            "training_loss": self.training_loss,
            "validation_loss": self.validation_loss,
            "duration_min": round((self.completed_at or time.time() - self.started_at) / 60, 1),
            "error": self.error,
        }


class PersonalTrainer:
    """
    Personal fine-tuning system for JARVIS.

    Approaches:
    1. OpenAI Fine-tuning API  — easiest, cloud-based, costs $
       - Best for GPT-4o-mini, automatically deployed
       - ~$8/1M tokens for gpt-4o-mini fine-tuning

    2. HuggingFace PEFT/LoRA   — local, free, requires GPU
       - Trains adapter weights on top of base model
       - 4-bit quantization support (QLoRA) for consumer GPUs
       - Merge to single model or use with PEFT runtime

    3. Axolotl (advanced)      — config-based local training
       - Supports many base models and training methods
       - DPO, RLHF, Instruct tuning

    What gets personalized:
    - Response style (tone, verbosity, personality)
    - Task priorities (what JARVIS emphasizes)
    - Domain knowledge (your field/industry)
    - Interaction patterns (how you prefer to communicate)
    """

    def __init__(self, dataset_builder=None):
        self.dataset_builder = dataset_builder
        self._jobs: Dict[str, TrainingJob] = {}
        self._active_job: Optional[str]    = None
        self._jobs_file = "data/fine_tuning/jobs.json"
        self._stats = {"jobs_started": 0, "jobs_completed": 0, "jobs_failed": 0}
        os.makedirs("data/fine_tuning", exist_ok=True)
        self._load_jobs()
        logger.info("PersonalTrainer initialized")

    # ── MAIN INTERFACE ────────────────────────────────────────────────────────

    async def train(
        self,
        config: TrainingConfig = None,
        auto_build_dataset: bool = True,
    ) -> TrainingJob:
        """
        Start a fine-tuning job.

        Args:
            config:             Training configuration
            auto_build_dataset: Build dataset from history before training

        Returns:
            TrainingJob with job ID and status
        """
        config = config or TrainingConfig()
        logger.info(f"Starting fine-tuning | method={config.method} model={config.base_model}")

        # Build dataset if needed
        if auto_build_dataset and self.dataset_builder:
            logger.info("Building training dataset...")
            build_result = await self.dataset_builder.build(
                include_synthetic=True,
                export_format="openai",
            )
            config.training_file   = build_result.get("output_path", "")
            val_path               = config.training_file.replace("jarvis_finetune", "val")
            config.validation_file = val_path if os.path.exists(val_path) else ""

            if not config.training_file:
                logger.error("Dataset build failed — no training file generated")
                job = TrainingJob(
                    job_id="failed_" + str(int(time.time())),
                    status="failed", base_model=config.base_model, config=config,
                    error="Dataset build failed",
                )
                return job

        # Validate dataset
        validation = self._validate_dataset(config.training_file)
        if not validation["valid"]:
            logger.error(f"Dataset validation failed: {validation['error']}")
            job = TrainingJob(
                job_id="failed_" + str(int(time.time())),
                status="failed", base_model=config.base_model, config=config,
                error=validation["error"],
            )
            return job

        logger.info(f"Dataset validated: {validation['example_count']} examples")

        # Start training
        if config.method == "openai_api":
            job = await self._train_openai(config)
        elif config.method == "lora":
            job = await self._train_lora(config)
        elif config.method == "axolotl":
            job = await self._train_axolotl(config)
        else:
            job = await self._train_openai(config)

        self._jobs[job.job_id] = job
        self._save_jobs()
        self._stats["jobs_started"] += 1
        return job

    # ── OPENAI FINE-TUNING ────────────────────────────────────────────────────

    async def _train_openai(self, config: TrainingConfig) -> TrainingJob:
        """Fine-tune via OpenAI API."""
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return TrainingJob(
                job_id="no_key", status="failed",
                base_model=config.base_model, config=config,
                error="OPENAI_API_KEY not set",
            )

        try:
            import openai
            client   = openai.AsyncOpenAI(api_key=api_key)
            loop     = asyncio.get_event_loop()

            # Upload training file
            logger.info(f"Uploading training file: {config.training_file}")
            with open(config.training_file, "rb") as f:
                upload = await client.files.create(file=f, purpose="fine-tune")
            train_file_id = upload.id
            logger.info(f"Training file uploaded: {train_file_id}")

            # Upload validation file if present
            val_file_id = None
            if config.validation_file and os.path.exists(config.validation_file):
                with open(config.validation_file, "rb") as f:
                    val_upload  = await client.files.create(file=f, purpose="fine-tune")
                val_file_id = val_upload.id

            # Create fine-tuning job
            ft_kwargs = {
                "training_file":   train_file_id,
                "model":           config.base_model,
                "suffix":          config.suffix,
                "hyperparameters": {
                    "n_epochs":     config.n_epochs,
                    "batch_size":   config.batch_size,
                    "learning_rate_multiplier": config.learning_rate,
                },
            }
            if val_file_id:
                ft_kwargs["validation_file"] = val_file_id

            ft_job = await client.fine_tuning.jobs.create(**ft_kwargs)
            job    = TrainingJob(
                job_id=ft_job.id, status=ft_job.status,
                base_model=config.base_model, config=config,
            )
            logger.info(f"OpenAI fine-tuning job created: {ft_job.id}")
            self._active_job = ft_job.id

            # Start async monitoring
            asyncio.create_task(self._monitor_openai_job(ft_job.id, job, client))
            return job

        except ImportError:
            return TrainingJob(
                job_id="no_openai", status="failed",
                base_model=config.base_model, config=config,
                error="openai package not installed: pip install openai",
            )
        except Exception as e:
            logger.error(f"OpenAI fine-tuning error: {e}")
            return TrainingJob(
                job_id="error", status="failed",
                base_model=config.base_model, config=config,
                error=str(e),
            )

    async def _monitor_openai_job(self, job_id: str, job: TrainingJob, client):
        """Poll OpenAI for job status updates."""
        logger.info(f"Monitoring job: {job_id}")
        while True:
            try:
                ft_job = await client.fine_tuning.jobs.retrieve(job_id)
                job.status = ft_job.status

                if ft_job.status == "succeeded":
                    job.completed_at      = time.time()
                    job.fine_tuned_model  = ft_job.fine_tuned_model or ""
                    job.status            = "done"
                    self._stats["jobs_completed"] += 1
                    self._save_jobs()
                    logger.info(f"✅ Fine-tuning complete! Model: {job.fine_tuned_model}")
                    break

                elif ft_job.status == "failed":
                    job.status = "failed"
                    job.error  = getattr(ft_job, "error", {}).get("message", "Unknown error")
                    self._stats["jobs_failed"] += 1
                    self._save_jobs()
                    logger.error(f"Fine-tuning failed: {job.error}")
                    break

                # Extract metrics from events
                try:
                    events = await client.fine_tuning.jobs.list_events(job_id, limit=5)
                    for event in events.data:
                        msg = getattr(event, "message", "")
                        if "loss" in msg.lower():
                            logger.info(f"Training event: {msg}")
                except Exception:
                    pass

                logger.info(f"Job {job_id}: {ft_job.status}")
                await asyncio.sleep(30)   # Poll every 30s

            except Exception as e:
                logger.warning(f"Monitor error: {e}")
                await asyncio.sleep(60)

    # ── LOCAL LORA TRAINING ───────────────────────────────────────────────────

    async def _train_lora(self, config: TrainingConfig) -> TrainingJob:
        """Train a LoRA adapter locally using HuggingFace PEFT."""
        job = TrainingJob(
            job_id=f"lora_{int(time.time())}",
            status="running",
            base_model=config.base_model,
            config=config,
        )
        self._jobs[job.job_id] = job

        try:
            loop = asyncio.get_event_loop()
            success = await loop.run_in_executor(None, lambda: self._run_lora_training(config, job))
            job.status = "done" if success else "failed"
            if success:
                job.completed_at = time.time()
                self._stats["jobs_completed"] += 1
                logger.info(f"✅ LoRA training complete! Model saved to: {config.output_dir}")
            else:
                self._stats["jobs_failed"] += 1
        except Exception as e:
            job.status = "failed"
            job.error  = str(e)
            self._stats["jobs_failed"] += 1
            logger.error(f"LoRA training error: {e}")

        self._save_jobs()
        return job

    def _run_lora_training(self, config: TrainingConfig, job: TrainingJob) -> bool:
        """Blocking LoRA training (runs in thread executor)."""
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
            from peft import LoraConfig, get_peft_model, TaskType
            from datasets import load_dataset

            os.makedirs(config.output_dir, exist_ok=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"LoRA training on device: {device}")

            # Load tokenizer + model
            tokenizer = AutoTokenizer.from_pretrained(config.base_model)
            tokenizer.pad_token = tokenizer.eos_token

            model = AutoModelForCausalLM.from_pretrained(
                config.base_model,
                device_map=device,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            )

            # Configure LoRA
            lora_config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                target_modules=["q_proj", "v_proj"],
            )
            model = get_peft_model(model, lora_config)
            model.print_trainable_parameters()

            # Load dataset
            dataset = load_dataset("json", data_files={
                "train": config.training_file,
                **({} if not config.validation_file else {"validation": config.validation_file}),
            })

            # Tokenize
            def tokenize(examples):
                texts = [json.dumps(msgs) for msgs in examples["messages"]]
                return tokenizer(texts, truncation=True, max_length=config.max_seq_length, padding=True)

            tokenized = dataset.map(tokenize, batched=True)

            # Training arguments
            args = TrainingArguments(
                output_dir=config.output_dir,
                num_train_epochs=config.n_epochs,
                per_device_train_batch_size=config.batch_size,
                learning_rate=config.learning_rate,
                logging_steps=10,
                save_strategy="epoch",
                seed=config.seed,
                fp16=device == "cuda",
                report_to="wandb" if config.use_wandb else "none",
            )

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=tokenized.get("train"),
                eval_dataset=tokenized.get("validation"),
                tokenizer=tokenizer,
            )

            train_result = trainer.train()
            trainer.save_model()
            tokenizer.save_pretrained(config.output_dir)

            job.training_loss = train_result.training_loss
            job.fine_tuned_model = config.output_dir
            logger.info(f"LoRA training complete | loss={train_result.training_loss:.4f}")
            return True

        except ImportError as e:
            job.error = f"Missing dependency: {e}. Install: pip install peft transformers datasets"
            logger.error(job.error)
            return False
        except Exception as e:
            job.error = str(e)
            logger.error(f"LoRA training error: {e}")
            return False

    async def _train_axolotl(self, config: TrainingConfig) -> TrainingJob:
        """Launch Axolotl-based training via subprocess."""
        import subprocess
        job = TrainingJob(
            job_id=f"axolotl_{int(time.time())}",
            status="running",
            base_model=config.base_model,
            config=config,
        )
        # Generate Axolotl config YAML
        axolotl_config = self._generate_axolotl_config(config)
        config_path    = os.path.join("data/fine_tuning", "axolotl_config.yaml")
        with open(config_path, "w") as f:
            f.write(axolotl_config)

        logger.info(f"Axolotl config written to: {config_path}")
        logger.info("Run: python -m axolotl.cli.train data/fine_tuning/axolotl_config.yaml")
        job.status = "queued"
        return job

    def _generate_axolotl_config(self, config: TrainingConfig) -> str:
        return f"""base_model: {config.base_model}
model_type: AutoModelForCausalLM
tokenizer_type: AutoTokenizer

datasets:
  - path: {config.training_file}
    type: sharegpt
    conversation: chatml

dataset_prepared_path: data/fine_tuning/prepared
val_set_size: 0.1
output_dir: {config.output_dir}

sequence_len: {config.max_seq_length}
sample_packing: false
pad_to_sequence_len: true

adapter: lora
lora_r: {config.lora_r}
lora_alpha: {config.lora_alpha}
lora_dropout: {config.lora_dropout}
lora_target_linear: true

num_epochs: {config.n_epochs}
micro_batch_size: {config.batch_size}
gradient_accumulation_steps: 4
learning_rate: {config.learning_rate}
lr_scheduler: cosine
warmup_steps: 10

train_on_inputs: false
group_by_length: false
bf16: auto
fp16:
tf32: false

gradient_checkpointing: true
logging_steps: 10
flash_attention: true

saves_per_epoch: 1
save_safetensors: true
"""

    # ── VALIDATION ────────────────────────────────────────────────────────────

    def _validate_dataset(self, filepath: str) -> Dict:
        """Validate training file format and quality."""
        if not filepath or not os.path.exists(filepath):
            return {"valid": False, "error": f"Training file not found: {filepath}"}
        try:
            examples = []
            with open(filepath, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        examples.append(json.loads(line))

            if len(examples) < 10:
                return {"valid": False, "error": f"Too few examples: {len(examples)} (need ≥10)"}

            # Validate format
            for i, ex in enumerate(examples[:5]):
                if "messages" not in ex:
                    return {"valid": False, "error": f"Example {i} missing 'messages' field"}
                roles = [m.get("role") for m in ex["messages"]]
                if "user" not in roles or "assistant" not in roles:
                    return {"valid": False, "error": f"Example {i} missing user/assistant messages"}

            return {
                "valid": True,
                "example_count": len(examples),
                "file_size_mb": round(os.path.getsize(filepath) / 1024 / 1024, 2),
            }
        except json.JSONDecodeError as e:
            return {"valid": False, "error": f"Invalid JSON in training file: {e}"}
        except Exception as e:
            return {"valid": False, "error": str(e)}

    # ── JOB MANAGEMENT ────────────────────────────────────────────────────────

    async def get_job_status(self, job_id: str) -> Optional[Dict]:
        job = self._jobs.get(job_id)
        if not job:
            return None
        # Refresh from OpenAI if running
        if job.status in ("running", "queued") and job.config.method == "openai_api":
            api_key = os.getenv("OPENAI_API_KEY", "")
            if api_key:
                try:
                    import openai
                    client = openai.AsyncOpenAI(api_key=api_key)
                    ft_job = await client.fine_tuning.jobs.retrieve(job_id)
                    job.status = ft_job.status
                    if ft_job.fine_tuned_model:
                        job.fine_tuned_model = ft_job.fine_tuned_model
                except Exception:
                    pass
        return job.to_dict()

    def list_jobs(self) -> List[Dict]:
        return [job.to_dict() for job in sorted(self._jobs.values(), key=lambda j: -j.started_at)]

    def get_best_model(self) -> Optional[str]:
        """Return the most recently completed fine-tuned model."""
        completed = [j for j in self._jobs.values()
                     if j.status == "done" and j.fine_tuned_model]
        if not completed:
            return None
        best = max(completed, key=lambda j: j.completed_at or 0)
        return best.fine_tuned_model

    async def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if not job:
            return False
        if job.config.method == "openai_api":
            try:
                import openai
                client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))
                await client.fine_tuning.jobs.cancel(job_id)
                job.status = "cancelled"
                self._save_jobs()
                return True
            except Exception as e:
                logger.error(f"Cancel error: {e}")
        return False

    # ── PERSISTENCE ───────────────────────────────────────────────────────────

    def _save_jobs(self):
        try:
            os.makedirs(os.path.dirname(self._jobs_file), exist_ok=True)
            with open(self._jobs_file, "w") as f:
                json.dump([job.to_dict() for job in self._jobs.values()], f, indent=2)
        except Exception as e:
            logger.debug(f"Jobs save error: {e}")

    def _load_jobs(self):
        if not os.path.exists(self._jobs_file):
            return
        try:
            with open(self._jobs_file) as f:
                for data in json.load(f):
                    job = TrainingJob(
                        job_id=data["job_id"],
                        status=data["status"],
                        base_model=data["base_model"],
                        config=TrainingConfig(),
                        fine_tuned_model=data.get("fine_tuned_model", ""),
                    )
                    self._jobs[job.job_id] = job
        except Exception as e:
            logger.debug(f"Jobs load error: {e}")

    def get_stats(self) -> dict:
        return {**self._stats, "total_jobs": len(self._jobs),
                "best_model": self.get_best_model()}

    def __repr__(self):
        return f"<PersonalTrainer jobs={len(self._jobs)} completed={self._stats['jobs_completed']}>"