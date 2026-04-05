import pygame
import string
import random
import math

SCALE_COEFFICIENT = 10
COLLISION_ELASTICITY = .6
MAX_SPEED = 300


class Force:
    def __init__(self, direction: pygame.Vector2):
        self.direction = direction

class Particle:
    def __init__(self, coord: pygame.Vector2, color:string, radius: float, velocity: pygame.Vector2, acceleration: pygame.Vector2, mass: float):
        self.coord = coord
        self.color = color
        self.radius = radius
        self.velocity = velocity
        self.acceleration = acceleration
        self.acceleration.y += 9.81
        self.mass = mass

    def update(self, dt):
        # time passing with velocity
        self.coord.x += self.velocity.x * dt * SCALE_COEFFICIENT
        self.coord.y += self.velocity.y * dt * SCALE_COEFFICIENT
        # and acceleration
        self.velocity.x += self.acceleration.x * dt
        self.velocity.y += self.acceleration.y * dt
        self.velocity *= 0.995
        self.acceleration = pygame.Vector2(0,0)

        

def collisionDetection(particles: list[Particle]):
    for i in range(len(particles)):
        for j in range(len(particles)):
            if i == j:
                continue

            a = particles[i]
            b = particles[j]

            diff = b.coord - a.coord
            distance: float = diff.length()
            
            if distance == 0:   # avoid division by zero
                continue

            min_dist = a.radius + b.radius

            if distance < min_dist:
                normal = diff/distance
                overlap = min_dist - distance
                total_mass = a.mass + b.mass
                a.coord -= normal * (overlap * (b.mass / total_mass))
                b.coord += normal * (overlap * (a.mass / total_mass))
                a_vel = a.velocity.dot(normal)
                b_vel = b.velocity.dot(normal)
                a_new = ((a.mass - b.mass) * a_vel + 2 * b.mass * b_vel) / total_mass
                b_new = ((b.mass - a.mass) * b_vel + 2 * a.mass * a_vel) / total_mass
                a.velocity += (a_new - a_vel) * normal * COLLISION_ELASTICITY
                b.velocity += (b_new - b_vel) * normal * COLLISION_ELASTICITY


# 0, 1, 2, 3: top, right, bottom, left
def wallCollision(particle:Particle, screen):
    speed = particle.velocity.length()
    if speed > MAX_SPEED:
        particle.velocity = particle.velocity.normalize() * MAX_SPEED
    if particle.coord.y - particle.radius <= 0: # top wall
        particle.coord.y = particle.radius
        particle.velocity.y = abs(particle.velocity.y) * 0.85
    if particle.coord.x + particle.radius >= screen.get_width(): # right wall
        particle.coord.x = screen.get_width() - particle.radius
        particle.velocity.x = -abs(particle.velocity.x) * 0.85
    if particle.coord.y + particle.radius >= screen.get_height(): # bottom wall
        particle.coord.y = screen.get_height() - particle.radius
        particle.velocity.y = -abs(particle.velocity.y) * 0.85
    if particle.coord.x - particle.radius <= 0: # left wall
        particle.coord.x = particle.radius
        particle.velocity.x = abs(particle.velocity.x) * 0.85

def gravity_pull(gravity_well: pygame.Vector2, particle: Particle, strength: float=80000):
    diff = particle.coord - gravity_well
    distance = diff.length()
    
    normal = diff/distance

    force = strength / (distance ** 2)

    particle.acceleration -= normal * force

def main():
    screen = pygame.display.set_mode((1280,720))
    particles: list[Particle] = []
    screen_middle = (screen.get_width()/2, screen.get_height()/2)
    pygame.init()
    for i in range(20):
        angle = (i / 20) * 2 * math.pi
        dist = random.randint(150, 300)

        x = (screen.get_width() / 2) + dist * math.cos(angle)
        y = (screen.get_height() / 2) + dist * math.sin(angle)

        # Tangential velocity — perpendicular to the radial direction
        speed = random.uniform(2.0, 4.0)
        vx = -math.sin(angle) * speed
        vy =  math.cos(angle) * speed

        particle = Particle(
            pygame.Vector2(x, y),
            (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255)),
            random.randint(8, 16),
            pygame.Vector2(vx, vy),
            pygame.Vector2(0, 0),
            random.randint(10, 50)
        )
        particles.append(particle)
    clock = pygame.time.Clock()
    running = True
    dt = 0
    gravity_well = pygame.Vector2(screen_middle)

    while running:
        # poll for events
        #pygame.QUIT event means the user clicked X to close the window
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    gravity_well = pygame.Vector2(pygame.mouse.get_pos())
            
        # fill the screen with a color to wipe anything from last frame
        trail_surface = pygame.Surface((1280, 720), pygame.SRCALPHA)
        trail_surface.fill((0, 0, 0, 15))  # lower alpha = longer trail
        screen.blit(trail_surface, (0, 0))

        # handle all particles on screen
        for particle in particles:
            # draw the particle
            pygame.draw.circle(screen, particle.color, particle.coord, particle.radius)
        
            gravity_pull(gravity_well, particle)
            # Move particle according to 
            particle.update(dt)

            # Wall collision detection
            wallCollision(particle, screen)


        collisionDetection(particles)

        # flip() the display to put the work on the screen

        pygame.display.flip()

        dt = clock.tick(60) / 1000  # limits FPS to 60



# The main guard
if __name__ == "__main__":
    main()