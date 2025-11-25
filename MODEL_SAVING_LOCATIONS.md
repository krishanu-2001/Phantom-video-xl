# Model Saving Locations in train_lora_howto100m.py

## Summary
Models are saved in **2 places**:

---

## 1. Top K Best Models (Validation-Based) ✅

**Function:** `save_top_k_models()`  
**Location:** Lines **391-437**

**When it's called:**
- **Line 248**: Inside `train_epoch()` when `current_global_step % val_steps == 0`
- **Line 296**: Also after handling remaining gradients

**Trigger:** Every **500 steps** (configurable via `--val_steps`)

**File naming:**
```python
checkpoint_path = os.path.join(output_dir, f"howto100m_lora_step_{step}_val_{val_loss:.4f}.pth")
```

**Example filenames:**
- `howto100m_lora_step_500_val_0.1234.pth`
- `howto100m_lora_step_1000_val_0.1156.pth`
- `howto100m_lora_step_1500_val_0.1089.pth`

**What it does:**
1. Saves current model after validation
2. Keeps only top **3** best models (configurable via `--save_top_k`)
3. Deletes worst model if more than 3 are saved
4. Models are sorted by validation loss (lower = better)

**Code snippet (Line 428):**
```python
save_lora_weights(model_for_saving, checkpoint_path)
logger.info(f"Saved model checkpoint: {checkpoint_path} (val_loss={val_loss:.4f}, step={step})")
```

---

## 2. Periodic Epoch Checkpoints ✅

**Location:** Main training loop  
**Lines:** **951-963**

**When it's called:**
- Every **5 epochs** (configurable via `--save_every`)
- At the **final epoch** (always saved)

**File naming:**
```python
checkpoint_path = os.path.join(
    args.output_dir,
    f"howto100m_lora_epoch_{epoch}.pth"
)
```

**Example filenames:**
- `howto100m_lora_epoch_5.pth`
- `howto100m_lora_epoch_10.pth`

**Code snippet (Line 958):**
```python
save_lora_weights(model_for_saving, checkpoint_path)
logger.info(f"Saved periodic checkpoint to {checkpoint_path}")
```

---

## Output Directory

**Default:** `./checkpoints/howto100m_lora`  
**Configurable via:** `--output_dir`

**Current status:**
- Directory exists: ✅
- Files saved: ❌ (No `.pth` files yet)

**Why no files yet?**
1. **Top K models**: Need to reach **500 steps** and run validation
2. **Periodic checkpoints**: Need to complete **5 epochs**

---

## How to Check Saved Models

```bash
# List all saved models
ls -lh checkpoints/howto100m_lora/*.pth

# Count saved models
ls checkpoints/howto100m_lora/*.pth | wc -l

# Check latest model
ls -lt checkpoints/howto100m_lora/*.pth | head -1
```

---

## Configuration

**Validation frequency:**
```bash
--val_steps 500  # Run validation every 500 steps
```

**Number of best models to keep:**
```bash
--save_top_k 3  # Keep top 3 best models
```

**Periodic save frequency:**
```bash
--save_every 5  # Save every 5 epochs
```

**Output directory:**
```bash
--output_dir ./checkpoints/howto100m_lora
```

