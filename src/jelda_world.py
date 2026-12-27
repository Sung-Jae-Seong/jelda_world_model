"""A Zelda-style game that runs headlessly and provides RGB frames."""

import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Player:
    """Player world position and health."""

    x: float = 0.0
    y: float = 0.0
    direction: int = 0  # Down, up, left, right
    hp: int = 6  # Half-heart units
    invulnerable: int = 0


@dataclass
class Enemy:
    """Enemy world position and combat state."""

    x: float
    y: float
    kind: int  # Slime, bat, spider
    hp: int
    last_attack: int = -1
    hurt: int = 0


class World:
    """Game state advanced by a seed and five action values."""

    def __init__(self, seed):
        self.seed = seed
        self.random = random.Random(seed)
        self.width = 160
        self.height = 144
        self.player = Player()
        self.enemies = []
        self.chunks = {}
        self.spawned_chunks = set()
        self.tick = 0
        self.moving = False
        self.attack_time = 0
        self.attack_cooldown = 0
        self.attack_id = 0
        self.attack_direction = 0

        assets = Path(__file__).resolve().parent.parent / 'Ninja_Adventure_Asset_Pack'
        floor = Image.open(assets / 'Backgrounds/Tilesets/TilesetFloor.png').convert('RGBA')
        nature = Image.open(assets / 'Backgrounds/Tilesets/TilesetNature.png').convert('RGBA')
        detail = Image.open(assets / 'Backgrounds/Tilesets/TilesetFloorDetail.png').convert('RGBA')
        self.ground = [[floor.crop((x * 16, 192, x * 16 + 16, 208))
                        for x in range(start, start + 4)] for start in (0, 11)]
        self.path = [floor.crop((x * 16, 80, x * 16 + 16, 96)) for x in range(4)]
        self.decorations = [
            nature.crop((0, 0, 32, 32)),
            nature.crop((224, 0, 256, 32)),
            detail.crop((80, 32, 96, 48)),
            nature.crop((64, 192, 80, 208)),
            detail.crop((208, 0, 224, 16)),
            nature.crop((0, 288, 48, 336)),
        ]
        walk = Image.open(assets / 'Actor/Character/NinjaGreen/SeparateAnim/Walk.png').convert('RGBA')
        idle = Image.open(assets / 'Actor/Character/NinjaGreen/SeparateAnim/Idle.png').convert('RGBA')
        attack = Image.open(assets / 'Actor/Character/NinjaGreen/SeparateAnim/Attack.png').convert('RGBA')
        self.walk = [[walk.crop((d * 16, f * 16, d * 16 + 16, f * 16 + 16))
                      for f in range(4)] for d in range(4)]
        self.idle = [idle.crop((d * 16, 0, d * 16 + 16, 16)) for d in range(4)]
        self.attack_sprites = [attack.crop((d * 16, 0, d * 16 + 16, 16)) for d in range(4)]
        self.enemy_sprites = []
        for name in ('Slime/Slime.png', 'BlueBat/SpriteSheet.png', 'SpiderRed/SpriteSheet.png'):
            sheet = Image.open(assets / 'Actor/Monster' / name).convert('RGBA')
            self.enemy_sprites.append([sheet.crop((0, f * 16, 16, f * 16 + 16)) for f in range(4)])
        arc = Image.open(assets / 'FX/Slash/SpriteSheetArc.png').convert('RGBA')
        slash = arc.crop((39, 5, 75, 32)).resize((24, 16), Image.Resampling.NEAREST)
        self.slash = [slash, slash.rotate(180), slash.rotate(270, expand=True),
                      slash.rotate(90, expand=True)]
        sword = Image.open(assets / 'Items/WeaponCharacter/Sword/Sprite.png').convert('RGBA')
        self.sword = [sword.rotate(180), sword, sword.rotate(90, expand=True),
                      sword.rotate(270, expand=True)]
        hearts = Image.open(assets / 'Ui/Receptacle/Heart.png').convert('RGBA')
        self.hearts = [hearts.crop((i * 16, 0, i * 16 + 16, 16)) for i in (0, 2, 4)]
        self._populate()


    def _chunk(self, cx, cy):
        key = (cx, cy)
        if key not in self.chunks:
            rng = random.Random(f'{self.seed}:{cx}:{cy}')
            biome = rng.randrange(5)
            floor = Image.new('RGB', (128, 128))
            objects = []
            solid = set()
            for y in range(8):
                for x in range(8):
                    tx, ty = cx * 8 + x, cy * 8 + y
                    road_y = round(3 * math.sin(tx / 15))
                    road = abs(ty - road_y) <= 1
                    tile = rng.randrange(4)
                    floor.paste(self.path[tile] if road else self.ground[biome == 0][tile], (x * 16, y * 16))
                    if not road and rng.random() < 0.13:
                        kind = biome
                        if biome in (0, 1) and rng.random() < 0.08:
                            kind = 5
                        image = self.decorations[kind]
                        px, py = tx * 16 + 8, ty * 16 + 16
                        objects.append((px, py, image))
                        if kind in (0, 1, 3, 5):
                            solid.add((tx, ty))
            self.chunks[key] = (floor, objects, solid)
        return self.chunks[key]

    def _blocked(self, x, y):
        for dx, dy in ((-4, -3), (4, -3), (-4, 3), (4, 3)):
            tx, ty = math.floor((x + dx) / 16), math.floor((y + dy) / 16)
            if (tx, ty) in self._chunk(tx // 8, ty // 8)[2]:
                return True
        return False

    def _populate(self):
        left = math.floor((self.player.x - self.width / 2 - 128) / 128)
        right = math.floor((self.player.x + self.width / 2 + 128) / 128)
        top = math.floor((self.player.y - self.height / 2 - 128) / 128)
        bottom = math.floor((self.player.y + self.height / 2 + 128) / 128)
        for cy in range(top, bottom + 1):
            for cx in range(left, right + 1):
                if (cx, cy) in self.spawned_chunks:
                    continue
                self.spawned_chunks.add((cx, cy))
                rng = random.Random(f'enemy:{self.seed}:{cx}:{cy}')
                for _ in range(5):
                    x, y = cx * 128 + rng.randrange(8, 120), cy * 128 + rng.randrange(8, 120)
                    if math.hypot(x - self.player.x, y - self.player.y) > 30 and not self._blocked(x, y):
                        kind = rng.randrange(3)
                        self.enemies.append(Enemy(x, y, kind, 2 if kind == 2 else 1))
                        break

    def visible_enemies(self):
        """Return the coordinates of enemies visible to the camera."""
        left, top = self.player.x - self.width / 2, self.player.y - self.height / 2
        return [(e.x, e.y) for e in self.enemies
                if left - 8 < e.x < left + self.width + 8
                and top - 8 < e.y < top + self.height + 8]

    def _attack_box(self):
        x, y = self.player.x, self.player.y
        return (
            (x - 12, y + 6, x + 12, y + 22),
            (x - 12, y - 22, x + 12, y - 6),
            (x - 22, y - 12, x - 6, y + 12),
            (x + 6, y - 12, x + 22, y + 12),
        )[self.attack_direction]

    def step(self, action):
        """Apply one action step and return contact, player-hit, and kill counts."""
        up, down, left, right, attack = action
        dx, dy = int(right) - int(left), int(down) - int(up)
        self.moving = bool(dx or dy)
        if dy:
            self.player.direction = 0 if dy > 0 else 1
        elif dx:
            self.player.direction = 3 if dx > 0 else 2
        if dx and dy:
            dx, dy = dx / math.sqrt(2), dy / math.sqrt(2)
        if not self._blocked(self.player.x + dx * 3, self.player.y):
            self.player.x += dx * 3
        if not self._blocked(self.player.x, self.player.y + dy * 3):
            self.player.y += dy * 3

        self.tick += 1
        self.player.invulnerable = max(0, self.player.invulnerable - 1)
        self.attack_time = max(0, self.attack_time - 1)
        self.attack_cooldown = max(0, self.attack_cooldown - 1)
        if attack and not self.attack_cooldown:
            self.attack_id += 1
            self.attack_direction = self.player.direction
            self.attack_time = 4
            self.attack_cooldown = 7
        self._populate()
        events = {
            'contact': 0,
            'player_hits': 0,
            'enemies_killed': 0,
        }
        attack_box = self._attack_box()
        for enemy in self.enemies[:]:
            enemy.hurt = max(0, enemy.hurt - 1)
            if (self.attack_time and enemy.last_attack != self.attack_id
                    and enemy.x + 8 > attack_box[0] and enemy.x - 8 < attack_box[2]
                    and enemy.y + 8 > attack_box[1] and enemy.y - 8 < attack_box[3]):
                enemy.last_attack = self.attack_id
                enemy.hp -= 1
                enemy.hurt = 4
                vx = enemy.x - self.player.x
                vy = enemy.y - self.player.y
                length = math.hypot(vx, vy) or 1
                nx, ny = enemy.x + 10 * vx / length, enemy.y + 10 * vy / length
                if not self._blocked(nx, ny):
                    enemy.x, enemy.y = nx, ny
                if enemy.hp <= 0:
                    self.enemies.remove(enemy)
                    events['enemies_killed'] += 1
                    continue
            distance = math.hypot(enemy.x - self.player.x, enemy.y - self.player.y)
            if 0 < distance < 100 and not enemy.hurt:
                speed = (1.2, 1.6, 1.0)[enemy.kind]
                nx = enemy.x + (self.player.x - enemy.x) / distance * speed
                ny = enemy.y + (self.player.y - enemy.y) / distance * speed
                if not self._blocked(nx, enemy.y):
                    enemy.x = nx
                if not self._blocked(enemy.x, ny):
                    enemy.y = ny
            if abs(enemy.x - self.player.x) < 11 and abs(enemy.y - self.player.y) < 11:
                events['contact'] = 1
                if not self.player.invulnerable:
                    self.player.hp -= 1
                    self.player.invulnerable = 15
                    events['player_hits'] += 1
                    if self.player.hp == 0:
                        self.player.hp = 6
                        self.enemies = [e for e in self.enemies
                                        if math.hypot(e.x - self.player.x, e.y - self.player.y) > 100]
                    break
        self.enemies = [e for e in self.enemies
                        if abs(e.x - self.player.x) < 500 and abs(e.y - self.player.y) < 500]
        if self.tick % 30 == 0 and sum(abs(e.x - self.player.x) < self.width and
                                       abs(e.y - self.player.y) < self.height for e in self.enemies) < 6:
            for _ in range(8):
                side = self.random.randrange(4)
                if side < 2:
                    x = self.player.x + (-1 if side == 0 else 1) * (self.width / 2 + 16)
                    y = self.player.y + self.random.uniform(-self.height / 2, self.height / 2)
                else:
                    x = self.player.x + self.random.uniform(-self.width / 2, self.width / 2)
                    y = self.player.y + (-1 if side == 2 else 1) * (self.height / 2 + 16)
                if not self._blocked(x, y):
                    kind = self.random.randrange(3)
                    self.enemies.append(Enemy(x, y, kind, 2 if kind == 2 else 1))
                    break
        return events

    def render(self):
        """Return an RGB uint8 frame without advancing the game."""
        left = round(self.player.x - self.width / 2)
        top = round(self.player.y - self.height / 2)
        frame = Image.new('RGB', (self.width, self.height))
        objects = []
        for cy in range((top - 48) // 128, (top + self.height + 48) // 128 + 1):
            for cx in range((left - 48) // 128, (left + self.width + 48) // 128 + 1):
                floor, decoration, _ = self._chunk(cx, cy)
                frame.paste(floor, (cx * 128 - left, cy * 128 - top))
                objects.extend(decoration)
        for enemy in self.enemies:
            if not enemy.hurt or self.tick % 2 == 0:
                objects.append((enemy.x, enemy.y + 8, self.enemy_sprites[enemy.kind][self.tick // 3 % 4]))
        if not self.player.invulnerable or self.tick % 2 == 0:
            sprite = (self.attack_sprites[self.attack_direction] if self.attack_time else
                      self.walk[self.player.direction][self.tick // 2 % 4] if self.moving else
                      self.idle[self.player.direction])
            objects.append((self.player.x, self.player.y + 8, sprite))
        for x, y, image in sorted(objects, key=lambda item: item[1]):
            frame.paste(image, (round(x - image.width / 2 - left), round(y - image.height - top)), image)
        if self.attack_time:
            x1, y1, _, _ = self._attack_box()
            image = self.slash[self.attack_direction]
            frame.paste(image, (round(x1 - left), round(y1 - top)), image)
            dx, dy = ((0, 10), (0, -10), (-10, 0), (10, 0))[self.attack_direction]
            image = self.sword[self.attack_direction]
            frame.paste(image, (round(self.player.x + dx - image.width / 2 - left),
                                round(self.player.y + dy - image.height / 2 - top)), image)
        for i in range(3):
            remaining = min(2, max(0, self.player.hp - i * 2))
            image = self.hearts[remaining]
            frame.paste(image, (4 + i * 16, 4), image)
        return np.asarray(frame)
