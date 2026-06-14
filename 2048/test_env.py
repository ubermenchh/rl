from env import Game2048

game = Game2048()
print(game.render())

for move in ["left", "up", "right", "down"]:
    direction = {"up": 0, "down": 1, "left": 2, "right": 3}[move]
    valid, score = game.move(direction)
    print(f"Move: {move}, Valid: {valid}, Score delta: {score}")
    print(game.render())