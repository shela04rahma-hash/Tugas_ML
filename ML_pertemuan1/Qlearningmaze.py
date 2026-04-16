import numpy as np

# Fungsi bantuan untuk melengkapi kode yang kurang
def take_action(state, action, maze):
    # Dimensi maze (3x3)
    n_rows, n_cols = maze.shape
    row, col = divmod(state, n_cols)
    
    # Definisi aksi: 0=up, 1=down, 2=left, 3=right
    if action == 0 and row > 0: row -= 1
    elif action == 1 and row < n_rows - 1: row += 1
    elif action == 2 and col > 0: col -= 1
    elif action == 3 and col < n_cols - 1: col += 1
    
    next_state = row * n_cols + col
    cell_value = maze[row, col]
    
    if cell_value == 1: # Nabrak tembok
        reward = -10
        done = True
        next_state = state # Kembali ke posisi semula
    elif cell_value == 2: # Sampai tujuan
        reward = 100
        done = True
    else: # Jalan biasa
        reward = -1
        done = False
        
    return next_state, reward, done

# Definisi environment (maze 3x3)
maze = np.array([
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 2]
])

q_table = np.zeros((9, 4))
alpha, gamma, epsilon = 0.1, 0.9, 0.1

# Training loop
for episode in range(1000):
    state = 0
    done = False
    while not done:
        if np.random.uniform(0, 1) < epsilon:
            action = np.random.randint(0, 4)
        else:
            action = np.argmax(q_table[state])
            
        next_state, reward, done = take_action(state, action, maze)
        
        q_table[state, action] += alpha * (reward + gamma * np.max(q_table[next_state]) - q_table[state, action])
        state = next_state

print("Training Selesai!")
print("Q-Table Hasil Training:")
print(q_table)