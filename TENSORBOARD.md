# How to open TensorBoard (the training graphs)

Do this once the code is set up and training has run (or is running).

### 1. Open a new Terminal window and activate the environment
```bash
conda activate marl
cd ~/Desktop/MARL_Environment_Cooperation
```

### 2. (First time only) install TensorBoard
```bash
pip install tensorboard
```

### 3. Start TensorBoard
```bash
tensorboard --logdir ./results/ --port 6007
```
Wait for it to print a line like: `TensorBoard 2.21.0 at http://localhost:6007/`

### 4. Open it in a browser
Go to: **http://localhost:6007**

### 5. What to look at
- Click the **SCALARS** tab.
- In the **filter box**, type `reward` → look at `episode_reward_mean` (should trend upward).
- Or type `ncorrect` → the poke / cooperation metrics.

---

### Good to know (all normal, not errors)
- **Leave the TensorBoard Terminal window open** while viewing. Closing it (or `Ctrl+C`) stops it.
  Open a *separate* Terminal window for anything else.
- **Empty page?** Training hasn't produced data yet — make sure a run has started, then click the
  **↻ refresh icon** (top-right).
- You'll see `TensorFlow installation not found - running with reduced feature set.` — **ignore it.**
  This project uses PyTorch; TensorBoard works fine without TensorFlow.
- **`could not bind to port 6007, it was already in use`?** TensorBoard is already running from a
  previous time. Either just open **http://localhost:6007** (it's already up), or free the port and
  retry:
  ```bash
  pkill -f tensorboard
  tensorboard --logdir ./results/ --port 6007
  ```
  (Or simply use a different port, e.g. `--port 6008`, and open http://localhost:6008.)
