#!/usr/bin/env python3
"""
prepare.py — FIXED infrastructure. Do not modify.

Generates the synthetic gridworld decision dataset used for training and
evaluation. Runs on CPU. Produces binary files consumed by the C++/CUDA
training and inference stack.

Task: partially-observable gridworld. An agent navigates an 8x8 grid with
random walls from a random start to a random goal. The expert policy is BFS
shortest path. Each episode is encoded as a token sequence of interleaved
observation and action tokens.

Token layout per timestep (6 tokens):
  [agent_x, agent_y, goal_x, goal_y, walls_bitmap, action]

  agent_x, agent_y, goal_x, goal_y: 0-7 (grid coordinates)
  walls_bitmap: 0-15 (4 bits: N=1, E=2, S=4, W=8, bit set = wall adjacent)
  action: 128 + action_id, where action_id in {0=up, 1=right, 2=down, 3=left}

Special tokens:
  BOS = 255, EOS = 254, PAD = 253

Action tokens are offset by 128 so the model can distinguish them from
observation bytes (0-127 range).

Output files (in data/):
  train.bin   — uint8 tokens, flat array [num_train_seqs * MAX_SEQ_LEN]
  train_len.bin — int32 sequence lengths [num_train_seqs]
  train_mask.bin — uint8 action-token mask [num_train_seqs * MAX_SEQ_LEN]
  val.bin, val_len.bin, val_mask.bin — same for validation
  meta.json   — vocab_size, max_seq_len, num sequences, etc.
"""

import json
import os
import struct
import sys
from collections import deque

# ---------------------------------------------------------------------------
# Fixed constants (DO NOT CHANGE)
# ---------------------------------------------------------------------------

GRID_SIZE = 8
MAX_STEPS = 40           # max timesteps per episode
TOKENS_PER_STEP = 6      # 5 obs bytes + 1 action byte
MAX_SEQ_LEN = 256        # padded sequence length (BOS + 40*6 + EOS = 243, pad to 256)
VOCAB_SIZE = 256

BOS_TOKEN = 255
EOS_TOKEN = 254
PAD_TOKEN = 253
ACTION_OFFSET = 128      # action tokens are 128..131

NUM_TRAIN_EPISODES = 20000
NUM_VAL_EPISODES = 2000
WALL_DENSITY = 0.15      # fraction of cells that are walls

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

ACTIONS = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # up, right, down, left
ACTION_NAMES = ["up", "right", "down", "left"]

# ---------------------------------------------------------------------------
# Gridworld generation
# ---------------------------------------------------------------------------

def generate_grid(rng):
    """Generate a random grid with walls. Returns (walls, start, goal).

    walls: set of (x, y) tuples that are blocked.
    start, goal: (x, y) tuples, guaranteed not walls and connected.
    """
    while True:
        walls = set()
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                if rng.random() < WALL_DENSITY:
                    walls.add((x, y))
        free = [(x, y) for x in range(GRID_SIZE) for y in range(GRID_SIZE)
                if (x, y) not in walls]
        if len(free) < 8:
            continue
        start = free[rng.randrange(len(free))]
        goal = free[rng.randrange(len(free))]
        if start == goal:
            continue
        # Check connectivity via BFS
        path = bfs_path(walls, start, goal)
        if path is not None and 2 <= len(path) <= MAX_STEPS:
            return walls, start, goal, path


def bfs_path(walls, start, goal):
    """BFS shortest path from start to goal avoiding walls.

    Returns list of action_ids, or None if unreachable.
    """
    if start == goal:
        return []
    visited = {start}
    queue = deque([(start, [])])
    while queue:
        (x, y), path = queue.popleft()
        for aid, (dx, dy) in enumerate(ACTIONS):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE):
                continue
            if (nx, ny) in walls or (nx, ny) in visited:
                continue
            new_path = path + [aid]
            if (nx, ny) == goal:
                return new_path
            visited.add((nx, ny))
            queue.append(((nx, ny), new_path))
    return None


def walls_bitmap(walls, x, y):
    """4-bit bitmap of adjacent walls: N=1, E=2, S=4, W=8."""
    bits = 0
    if (x, y - 1) in walls or y == 0:
        bits |= 1
    if (x + 1, y) in walls or x == GRID_SIZE - 1:
        bits |= 2
    if (x, y + 1) in walls or y == GRID_SIZE - 1:
        bits |= 4
    if (x - 1, y) in walls or x == 0:
        bits |= 8
    return bits


def episode_to_tokens(walls, start, goal, path):
    """Convert an episode to a token sequence.

    Returns (tokens, action_mask) where action_mask[i] = 1 if tokens[i] is an
    action token (used for computing action-only loss).
    """
    tokens = [BOS_TOKEN]
    action_mask = [0]

    x, y = start
    for step, aid in enumerate(path):
        # Observation tokens
        tokens.extend([x, y, goal[0], goal[1], walls_bitmap(walls, x, y)])
        action_mask.extend([0, 0, 0, 0, 0])
        # Action token
        tokens.append(ACTION_OFFSET + aid)
        action_mask.append(1)
        # Apply action
        dx, dy = ACTIONS[aid]
        x, y = x + dx, y + dy

    # Final observation (at goal)
    tokens.extend([x, y, goal[0], goal[1], walls_bitmap(walls, x, y)])
    action_mask.extend([0, 0, 0, 0, 0])
    tokens.append(EOS_TOKEN)
    action_mask.append(0)

    return tokens, action_mask


def generate_dataset(num_episodes, seed):
    """Generate num_episodes episodes. Returns (all_tokens, all_lens, all_masks)."""
    import random
    rng = random.Random(seed)

    all_tokens = []
    all_lens = []
    all_masks = []

    for _ in range(num_episodes):
        walls, start, goal, path = generate_grid(rng)
        tokens, mask = episode_to_tokens(walls, start, goal, path)

        # Pad to MAX_SEQ_LEN
        seq_len = len(tokens)
        if seq_len > MAX_SEQ_LEN:
            tokens = tokens[:MAX_SEQ_LEN]
            mask = mask[:MAX_SEQ_LEN]
            seq_len = MAX_SEQ_LEN
        pad_len = MAX_SEQ_LEN - seq_len
        tokens.extend([PAD_TOKEN] * pad_len)
        mask.extend([0] * pad_len)

        all_tokens.extend(tokens)
        all_lens.append(seq_len)
        all_masks.extend(mask)

    return all_tokens, all_lens, all_masks


# ---------------------------------------------------------------------------
# Binary I/O
# ---------------------------------------------------------------------------

def write_split(name, tokens, lens, masks):
    """Write one dataset split to binary files."""
    os.makedirs(CACHE_DIR, exist_ok=True)

    with open(os.path.join(CACHE_DIR, f"{name}.bin"), "wb") as f:
        f.write(bytes(tokens))

    with open(os.path.join(CACHE_DIR, f"{name}_len.bin"), "wb") as f:
        f.write(struct.pack(f"<{len(lens)}i", *lens))

    with open(os.path.join(CACHE_DIR, f"{name}_mask.bin"), "wb") as f:
        f.write(bytes(masks))

    n = len(lens)
    print(f"  {name}: {n} sequences, {sum(lens)} total tokens, "
          f"avg len {sum(lens)/n:.1f}")


def main():
    print(f"Cache directory: {CACHE_DIR}")
    print(f"Grid: {GRID_SIZE}x{GRID_SIZE}, wall density: {WALL_DENSITY}")
    print(f"Max steps: {MAX_STEPS}, max seq len: {MAX_SEQ_LEN}")
    print()

    print("Generating training data...")
    train_tokens, train_lens, train_masks = generate_dataset(
        NUM_TRAIN_EPISODES, seed=42)
    write_split("train", train_tokens, train_lens, train_masks)

    print("Generating validation data...")
    val_tokens, val_lens, val_masks = generate_dataset(
        NUM_VAL_EPISODES, seed=123)
    write_split("val", val_tokens, val_lens, val_masks)

    meta = {
        "vocab_size": VOCAB_SIZE,
        "max_seq_len": MAX_SEQ_LEN,
        "grid_size": GRID_SIZE,
        "max_steps": MAX_STEPS,
        "tokens_per_step": TOKENS_PER_STEP,
        "num_train": len(train_lens),
        "num_val": len(val_lens),
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "pad_token": PAD_TOKEN,
        "action_offset": ACTION_OFFSET,
        "num_actions": len(ACTIONS),
    }
    with open(os.path.join(CACHE_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print()
    print("Done. Ready to train.")
    print(f"  Build and run: python3 modal_run.py")
    print(f"  Or on Colab:   python3 colab_run.py")


if __name__ == "__main__":
    main()
