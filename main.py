import pygame
import numpy as np
import random

SCALE_COEFFICIENT = 1
MAX_SPEED = 400
SMOOTHING_RADIUS = 35
REST_DENSITY = 7000
STIFFNESS = 1
VISCOCITY = 0.5


def smoothing_kernel(dist, h):
    return np.maximum(0, h - dist) ** 2


def smoothing_kernel_gradient(dist, h):
    return 2 * np.maximum(0, h - dist)


def build_neighbor_pairs(positions, h):
    """Spatial grid -> list of neighbor pair index arrays. Each pair stored once (i < j)."""
    N = len(positions)
    grid = {}
    for idx in range(N):
        cx = int(positions[idx, 0] / h)
        cy = int(positions[idx, 1] / h)
        key = (cx, cy)
        if key not in grid:
            grid[key] = []
        grid[key].append(idx)

    i_list, j_list = [], []
    for idx in range(N):
        cx = int(positions[idx, 0] / h)
        cy = int(positions[idx, 1] / h)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cell = (cx + dx, cy + dy)
                if cell in grid:
                    for jdx in grid[cell]:
                        if jdx > idx:
                            i_list.append(idx)
                            j_list.append(jdx)

    if not i_list:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros((0, 2)), np.zeros(0)

    i_arr = np.array(i_list, dtype=np.int32)
    j_arr = np.array(j_list, dtype=np.int32)
    diff = positions[i_arr] - positions[j_arr]
    dist = np.linalg.norm(diff, axis=1)

    valid = (dist > 0) & (dist < h)
    return i_arr[valid], j_arr[valid], diff[valid], dist[valid]


def calculate_densities(i_arr, j_arr, dist_arr, masses, h, N):
    w = smoothing_kernel(dist_arr, h)
    densities = masses * (h ** 2)  # self-contribution
    densities += np.bincount(i_arr, weights=masses[j_arr] * w, minlength=N)
    densities += np.bincount(j_arr, weights=masses[i_arr] * w, minlength=N)
    return densities


def calculate_pressures(densities):
    return np.maximum(0, STIFFNESS * (densities - REST_DENSITY))


def calculate_forces(i_arr, j_arr, diff_arr, dist_arr, velocities, densities, pressures, h, N):
    if len(i_arr) == 0:
        return np.zeros((N, 2))

    direction = diff_arr / dist_arr[:, np.newaxis]  # points from j to i
    grad_w = smoothing_kernel_gradient(dist_arr, h)
    w = smoothing_kernel(dist_arr, h)

    safe_di = np.maximum(densities[i_arr], 1e-10)
    safe_dj = np.maximum(densities[j_arr], 1e-10)
    avg_p = (pressures[i_arr] + pressures[j_arr]) * 0.5
    vel_diff = velocities[j_arr] - velocities[i_arr]

    # Force on i from j
    pf_i = avg_p * grad_w / safe_di
    vf_i = w * VISCOCITY / safe_di
    fx_i = direction[:, 0] * pf_i + vel_diff[:, 0] * vf_i
    fy_i = direction[:, 1] * pf_i + vel_diff[:, 1] * vf_i

    # Force on j from i (opposite direction, normalized by j's density)
    pf_j = avg_p * grad_w / safe_dj
    vf_j = w * VISCOCITY / safe_dj
    fx_j = -direction[:, 0] * pf_j - vel_diff[:, 0] * vf_j
    fy_j = -direction[:, 1] * pf_j - vel_diff[:, 1] * vf_j

    acc_x = (np.bincount(i_arr, weights=fx_i, minlength=N) +
             np.bincount(j_arr, weights=fx_j, minlength=N))
    acc_y = (np.bincount(i_arr, weights=fy_i, minlength=N) +
             np.bincount(j_arr, weights=fy_j, minlength=N))

    return np.column_stack([acc_x, acc_y])


def apply_wall_collision(positions, velocities, screen_w, screen_h, radius):
    hit = positions[:, 1] - radius <= 0
    positions[hit, 1] = radius
    velocities[hit, 1] = np.abs(velocities[hit, 1]) * 0.3

    hit = positions[:, 1] + radius >= screen_h
    positions[hit, 1] = screen_h - radius
    velocities[hit, 1] = -np.abs(velocities[hit, 1]) * 0.3

    hit = positions[:, 0] - radius <= 0
    positions[hit, 0] = radius
    velocities[hit, 0] = np.abs(velocities[hit, 0]) * 0.3

    hit = positions[:, 0] + radius >= screen_w
    positions[hit, 0] = screen_w - radius
    velocities[hit, 0] = -np.abs(velocities[hit, 0]) * 0.3


def main():
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))

    cols, rows = 60, 40
    spacing = 10
    N = cols * rows
    radius = 4

    start_x = screen.get_width() / 2 - (cols * spacing) / 2
    start_y = 100

    positions = np.zeros((N, 2))
    velocities = np.zeros((N, 2))
    masses = np.ones(N)

    for row in range(rows):
        for col in range(cols):
            i = row * cols + col
            positions[i, 0] = start_x + col * spacing + random.uniform(-2, 2)
            positions[i, 1] = start_y + row * spacing + random.uniform(-2, 2)

    clock = pygame.time.Clock()
    running = True
    dt = 1 / 60
    SUBSTEPS = 1

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        sub_dt = dt / SUBSTEPS
        for _ in range(SUBSTEPS):
            i_arr, j_arr, diff_arr, dist_arr = build_neighbor_pairs(positions, SMOOTHING_RADIUS)

            densities = calculate_densities(i_arr, j_arr, dist_arr, masses, SMOOTHING_RADIUS, N)
            pressures = calculate_pressures(densities)

            accelerations = calculate_forces(i_arr, j_arr, diff_arr, dist_arr, velocities, densities, pressures, SMOOTHING_RADIUS, N)
            accelerations[:, 1] += 15  # gravity

            positions += velocities * sub_dt * SCALE_COEFFICIENT
            velocities += accelerations * sub_dt

            speeds = np.linalg.norm(velocities, axis=1, keepdims=True)
            too_fast = speeds > MAX_SPEED
            safe_speeds = np.where(too_fast, speeds, 1.0)
            velocities = np.where(too_fast, velocities / safe_speeds * MAX_SPEED, velocities)

            apply_wall_collision(positions, velocities, screen.get_width(), screen.get_height(), radius)

        screen.fill("black")
        velocities *= 0.999

        for i in range(N):
            pygame.draw.circle(screen, (100, 150, 255), (int(positions[i, 0]), int(positions[i, 1])), radius)

        pygame.display.flip()
        fps = clock.get_fps()
        avg_density = densities.mean()
        pygame.display.set_caption(f"FPS: {fps:.0f} | density: {avg_density:.0f} | particles: {N}")
        dt = clock.tick(60) / 1000


if __name__ == "__main__":
    main()
