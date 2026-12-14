# --- imports ---

# import basic libraries
import math
import random

# import physics library
import pybullet as pb

# import maze libraries
import mazepy as mp
import networkx as nx

# import configs
from .config import *


# --- definitions ---

# build wall in simulation 
def build_wall(*, instance_id, pos=[0,0], rot=0):
    # define visual element
    vis = pb.createVisualShape(
        shapeType = pb.GEOM_BOX,
        halfExtents = [(tile_size + wall_thickness)/2, wall_thickness/2, wall_height/2],
        visualFramePosition = [(tile_size + wall_thickness)/2, 0, 0],
        physicsClientId = instance_id
        )
    # define hitbox
    col = pb.createCollisionShape(
        shapeType = pb.GEOM_BOX,
        halfExtents = [(tile_size + wall_thickness)/2, wall_thickness/2, wall_height/2],
        collisionFramePosition = [(tile_size + wall_thickness)/2, 0, 0],
        physicsClientId = instance_id
        )
    # add object to simulation
    pb.createMultiBody(
        baseCollisionShapeIndex=col,
        baseVisualShapeIndex=vis,
        basePosition=[pos[0], pos[1], wall_height/2],
        baseOrientation=pb.getQuaternionFromEuler([0, 0, math.radians(rot)]),
        physicsClientId = instance_id
    )


# --- class ---

# class for all maze functions
class maze:

    # generate a maze from a seed and build it in the simulation environment
    @staticmethod
    def setup(*, instance_id, rows=default_maze_dimentions[1], collums=default_maze_dimentions[0], seed=default_seed):

        # generate the maze from the seed
        if seed != None:
            random.seed(seed)
        maze = mp.grids.Grid(rows, collums)
        mp.algorithms.Kruskals(maze)
        #maze.show

        # build the maze in the simulation
        for r in range(rows):
            for c in range(collums):

                tile = maze[rows - (r+1), c]
                links = tile.links()

                if tile.south not in links:
                    build_wall(instance_id=instance_id, pos=[tile_size*(c), tile_size*(r)], rot=0)
                if tile.west not in links:
                    build_wall(instance_id=instance_id, pos=[tile_size*(c), tile_size*(r)], rot=90)
                if r+1 == rows and tile.north not in links:
                    build_wall(instance_id=instance_id, pos=[tile_size*(c), tile_size*(r+1)], rot=0)
                if c+1 == collums and tile.east not in links:
                    build_wall(instance_id=instance_id, pos=[tile_size*(c+1), tile_size*(r)], rot=90)
        return maze

    # determine the distance and path between two tiles in the maze
    @staticmethod
    def solve(*, maze, start_tile=default_start_tile, end_tile=default_end_tile):
        # format the maze for the library
        g = nx.Graph()
        for c in range(maze.columns):
            for r in range(maze.rows):
                tile = maze[c, r]
                for wall in tile.links():
                    g.add_edge(tile, wall)

        # define start in maze
        start = maze[maze.rows - (1+start_tile[1]), start_tile[0]]
        # define end in maze
        end = maze[maze.rows - (1+end_tile[1]), end_tile[0]]

        # get all steps to reach end from start
        tiles = nx.shortest_path(g, start, end)

        # reformat solution
        path = []
        for c, n in zip(tiles, tiles[1:]):
            match (c.column - n.column, n.row - c.row):
                case (0, 1):
                    path.insert(0, "up")
                case (0, -1):
                    path.insert(0, "down")
                case (1, 0):
                    path.insert(0, "right")
                case (-1, 0):
                    path.insert(0, "left")

        # return solution
        return path

    # get wall of a select tile from maze
    @staticmethod
    def get_walls(*, maze, row, collum):
        tile = maze[maze.rows - (1+row), collum]
        links = tile.links()
        walls = {
            "down": tile.south not in links,
            "left": tile.west not in links,
            "up": tile.north not in links,
            "right": tile.east not in links
        }
        return walls
        