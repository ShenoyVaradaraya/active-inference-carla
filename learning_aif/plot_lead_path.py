#!/usr/bin/env python

"""
Plot Lead Vehicle Path in CARLA (Birds-Eye View)
------------------------------------------------
This script plots the path that the lead vehicle would take in learning-aif
without spawning any vehicles. The path is visualized in birds-eye view in CARLA.
"""

import glob
import os
import sys
import time
import argparse
import logging
import random

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

import carla

# Global parameters (matching main.py)
SECONDS_PER_STEP = 0.1
TARGET_HEADWAY = 15.0

def generate_lead_vehicle_path(world, spawn_point, scenario='town03', duration_seconds=80):
    """
    Generate the path that the lead vehicle would take.
    Uses the same logic as in main.py
    
    Args:
        world: CARLA world object
        spawn_point: Starting spawn point
        scenario: CARLA map name
        duration_seconds: Duration of path in seconds (default: 80)
        
    Returns:
        List of waypoint locations representing the path
    """
    map_obj = world.get_map()
    
    # Calculate lead vehicle spawn location (matching main.py logic)
    if scenario == 'town03':
        lead_spawn = carla.Transform(
            spawn_point.location + carla.Location(x=-TARGET_HEADWAY+5),
            spawn_point.rotation)
    else:  # town01 or other
        lead_spawn = carla.Transform(
            spawn_point.location + carla.Location(y=-TARGET_HEADWAY+5),
            spawn_point.rotation)
    
    # Get waypoints along the road from spawn point (matching main.py)
    current_waypoint = map_obj.get_waypoint(lead_spawn.location)
    route_waypoints = []
    
    # Calculate number of waypoints needed for the duration
    # Lead vehicle speed is approximately 5.0 m/s (as in main.py)
    # Waypoints are 5.0 meters apart
    # So: num_waypoints = (duration_seconds * speed) / waypoint_distance
    lead_speed = 5.0  # m/s (matching main.py velocity limit)
    waypoint_distance = 5.0  # meters
    num_waypoints = int((duration_seconds * lead_speed) / waypoint_distance)
    
    # Generate route by following waypoints ahead (deterministic path)
    # This matches the logic in main.py lines 154-160
    for i in range(num_waypoints):
        next_waypoints = current_waypoint.next(waypoint_distance)  # 5 meters ahead
        if next_waypoints:
            current_waypoint = next_waypoints[0]
            route_waypoints.append(current_waypoint.transform.location)
        else:
            break
    
    return route_waypoints, lead_spawn.location

def draw_path_in_carla(world, path_points, duration=0.0):
    """
    Draw the path in CARLA using debug drawing.
    
    Args:
        world: CARLA world object
        path_points: List of carla.Location points to draw
        duration: How long the visualization should stay (0.0 = permanent)
    """
    debug = world.debug
    
    if not path_points:
        logging.warning("No path points to draw")
        return
    
    # Draw path as connected lines
    for i in range(len(path_points) - 1):
        # Color gradient from red (start) to yellow (end)
        r = 255
        g = min(255, int((i / len(path_points)) * 255))
        b = 0
        
        # Draw line between consecutive points
        debug.draw_line(
            path_points[i] + carla.Location(z=0.5),  # Slightly above ground
            path_points[i+1] + carla.Location(z=0.5),
            thickness=0.2,
            color=carla.Color(r, g, b),
            life_time=duration
        )
        
        # Draw point at each waypoint
        debug.draw_point(
            path_points[i] + carla.Location(z=0.5),
            size=0.15,
            color=carla.Color(r, g, b),
            life_time=duration
        )
    
    # Draw start marker (larger, different color)
    if path_points:
        debug.draw_point(
            path_points[0] + carla.Location(z=0.5),
            size=0.3,
            color=carla.Color(255, 0, 0),
            life_time=duration
        )
        # Draw arrow or marker at start
        if len(path_points) > 1:
            debug.draw_arrow(
                path_points[0] + carla.Location(z=0.5),
                path_points[1] + carla.Location(z=0.5),
                thickness=0.2,
                arrow_size=0.3,
                color=carla.Color(255, 0, 0),
                life_time=duration
            )
    
    # Draw goal marker (end point) - larger, distinct color (green)
    if path_points and len(path_points) > 1:
        goal_location = path_points[-1] + carla.Location(z=0.5)
        # Draw large goal marker
        debug.draw_point(
            goal_location,
            size=0.3,
            color=carla.Color(0, 255, 0),  # Green for goal
            life_time=duration
        )
        # Draw arrow pointing to goal from second-to-last point
        debug.draw_arrow(
            path_points[-2] + carla.Location(z=0.5),
            goal_location,
            thickness=0.2,
            arrow_size=0.3,
            color=carla.Color(0, 255, 0),
            life_time=duration
        )
    elif path_points:
        # If only one point, just draw the goal marker
        debug.draw_point(
            path_points[-1] + carla.Location(z=0.5),
            size=0.3,
            color=carla.Color(0, 255, 0),
            life_time=duration
        )
    
    # Mark turn regions: 20-30s and 50-60s
    # Since waypoints are 5m apart and vehicle moves at 5 m/s, each waypoint = 1 second
    # First turn: 20-30 seconds (waypoints 20-30, 0-indexed: 19-29)
    turn1_start_idx = 20
    turn1_end_idx = 30
    
    # Second turn: 50-60 seconds (waypoints 50-60, 0-indexed: 49-59)
    turn2_start_idx = 55
    turn2_end_idx = 65
    
    # Draw first turn region markers (blue/cyan) - very visible
    if len(path_points) > turn1_start_idx:
        # Start of first turn
        turn1_start_loc = path_points[min(turn1_start_idx, len(path_points)-1)] + carla.Location(z=0.5)
        # Draw large box marker
        debug.draw_box(
            carla.BoundingBox(turn1_start_loc, carla.Vector3D(3.0, 3.0, 3.0)),
            carla.Rotation(),
            thickness=0.5,
            color=carla.Color(0, 200, 255),  # Cyan/blue
            life_time=duration
        )
        # Draw large point marker
        debug.draw_point(
            turn1_start_loc,
            size=0.5,
            color=carla.Color(0, 200, 255),
            life_time=duration
        )
        # Draw text label above
        debug.draw_string(
            turn1_start_loc + carla.Location(z=5.0),
            "TURN 1 START (20s)",
            draw_shadow=True,
            color=carla.Color(0, 200, 255),
            life_time=duration,
            persistent_lines=True
        )
    
    if len(path_points) > turn1_end_idx:
        # End of first turn
        turn1_end_loc = path_points[min(turn1_end_idx, len(path_points)-1)] + carla.Location(z=0.5)
        debug.draw_box(
            carla.BoundingBox(turn1_end_loc, carla.Vector3D(3.0, 3.0, 3.0)),
            carla.Rotation(),
            thickness=0.5,
            color=carla.Color(0, 200, 255),  # Cyan/blue
            life_time=duration
        )
        debug.draw_point(
            turn1_end_loc,
            size=0.5,
            color=carla.Color(0, 200, 255),
            life_time=duration
        )
        debug.draw_string(
            turn1_end_loc + carla.Location(z=5.0),
            "TURN 1 END (30s)",
            draw_shadow=True,
            color=carla.Color(0, 200, 255),
            life_time=duration,
            persistent_lines=True
        )
    
    # Draw second turn region markers (magenta/purple) - very visible
    if len(path_points) > turn2_start_idx:
        # Start of second turn
        turn2_start_loc = path_points[min(turn2_start_idx, len(path_points)-1)] + carla.Location(z=0.5)
        debug.draw_box(
            carla.BoundingBox(turn2_start_loc, carla.Vector3D(3.0, 3.0, 3.0)),
            carla.Rotation(),
            thickness=0.5,
            color=carla.Color(255, 0, 255),  # Magenta
            life_time=duration
        )
        debug.draw_point(
            turn2_start_loc,
            size=0.5,
            color=carla.Color(255, 0, 255),
            life_time=duration
        )
        debug.draw_string(
            turn2_start_loc + carla.Location(z=5.0),
            "TURN 2 START (50s)",
            draw_shadow=True,
            color=carla.Color(255, 0, 255),
            life_time=duration,
            persistent_lines=True
        )
    
    if len(path_points) > turn2_end_idx:
        # End of second turn
        turn2_end_loc = path_points[min(turn2_end_idx, len(path_points)-1)] + carla.Location(z=0.5)
        debug.draw_box(
            carla.BoundingBox(turn2_end_loc, carla.Vector3D(3.0, 3.0, 3.0)),
            carla.Rotation(),
            thickness=0.5,
            color=carla.Color(255, 0, 255),  # Magenta
            life_time=duration
        )
        debug.draw_point(
            turn2_end_loc,
            size=0.5,
            color=carla.Color(255, 0, 255),
            life_time=duration
        )
        debug.draw_string(
            turn2_end_loc + carla.Location(z=5.0),
            "TURN 2 END (60s)",
            draw_shadow=True,
            color=carla.Color(255, 0, 255),
            life_time=duration,
            persistent_lines=True
        )

def setup_birds_eye_view(world, path_points):
    """
    Set up a birds-eye view camera to view the path.
    
    Args:
        world: CARLA world object
        path_points: List of path points to center the view on
    """
    if not path_points:
        logging.warning("No path points for camera setup")
        return
    
    spectator = world.get_spectator()
    
    # Calculate center of path
    center_x = sum(p.x for p in path_points) / len(path_points)
    center_y = sum(p.y for p in path_points) / len(path_points)
    center_z = sum(p.z for p in path_points) / len(path_points)
    
    # Calculate bounding box to determine appropriate height
    min_x = min(p.x for p in path_points)
    max_x = max(p.x for p in path_points)
    min_y = min(p.y for p in path_points)
    max_y = max(p.y for p in path_points)
    
    # Calculate distance to cover the path
    width = max_x - min_x
    height = max_y - min_y
    max_dimension = max(width, height)
    
    # Set camera height based on path size (with some margin)
    camera_height = max(50.0, max_dimension * 1.5)
    
    # Position camera above center, looking straight down
    camera_location = carla.Location(
        x=center_x,
        y=center_y,
        z=center_z + camera_height
    )
    
    # Look straight down (pitch = -90 degrees)
    camera_rotation = carla.Rotation(pitch=-90, yaw=0, roll=0)
    
    camera_transform = carla.Transform(camera_location, camera_rotation)
    spectator.set_transform(camera_transform)
    
    logging.info(f"Birds-eye view camera set at height {camera_height:.2f}m above path center")

def main():
    """Main function to plot the lead vehicle path in CARLA"""
    argparser = argparse.ArgumentParser(
        description='Plot Lead Vehicle Path in Birds-Eye View')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '--scenario',
        default='town03',
        help='CARLA map to use (default: town03)')
    argparser.add_argument(
        '--duration',
        default=0,
        type=float,
        help='How long to keep the visualization running in seconds (0 = run until interrupted, default: 0)')
    argparser.add_argument(
        '--path-duration',
        default=80,
        type=float,
        help='Duration of path to generate in seconds (default: 80)')
    
    args = argparser.parse_args()
    
    # Setup logging
    logging.basicConfig(format='%(levelname)s: %(message)s', level=logging.INFO)
    logging.info('Connecting to CARLA server %s:%s', args.host, args.port)
    
    try:
        # Connect to CARLA server
        client = carla.Client(args.host, args.port)
        client.set_timeout(10.0)
        
        # Load desired map
        world = client.load_world(f'Town{args.scenario[-2:]}')
        world.set_weather(carla.WeatherParameters.ClearNoon)
        
        # Set synchronous mode for consistent behavior
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = SECONDS_PER_STEP
        world.apply_settings(settings)
        
        # Get traffic manager and set random seed for consistency (matching main.py)
        traffic_manager = client.get_trafficmanager()
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(42)
        random.seed(42)  # Also set Python random seed for consistency
        
        # Get spawn points
        spawn_points = world.get_map().get_spawn_points()
        
        # Use the same spawn point as in main.py
        if args.scenario == 'town03':
            spawn_point = spawn_points[104]  # 104 for town03
        else:
            spawn_point = spawn_points[83]   # 83 for town01 (default fallback)
        
        logging.info(f"Using spawn point for {args.scenario}")
        
        # Generate the path (same logic as main.py)
        path_points, start_location = generate_lead_vehicle_path(world, spawn_point, args.scenario)
        
        if not path_points:
            logging.error("Failed to generate path. Exiting.")
            return
        
        logging.info(f"Generated path with {len(path_points)} waypoints")
        logging.info(f"Path starts at: ({start_location.x:.2f}, {start_location.y:.2f}, {start_location.z:.2f})")
        
        # Set up birds-eye view camera
        setup_birds_eye_view(world, path_points)
        
        # Draw the path
        draw_path_in_carla(world, path_points, duration=0.0)  # 0.0 = permanent
        
        logging.info("Path visualization complete. Path is now visible in CARLA.")
        logging.info("Press Ctrl+C to exit.")
        
        # Keep the visualization running
        if args.duration > 0:
            # Run for specified duration
            steps = int(args.duration / SECONDS_PER_STEP)
            for _ in range(steps):
                world.tick()
                time.sleep(SECONDS_PER_STEP)
        else:
            # Run until interrupted
            try:
                while True:
                    world.tick()
                    time.sleep(SECONDS_PER_STEP)
            except KeyboardInterrupt:
                logging.info("Interrupted by user")
        
    except KeyboardInterrupt:
        logging.info("User interrupted visualization.")
    
    except Exception as e:
        logging.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Clean up
        logging.info("Cleaning up...")
        if 'world' in locals():
            # Disable synchronous mode
            settings = world.get_settings()
            settings.synchronous_mode = False
            world.apply_settings(settings)
        
        logging.info("Done.")


if __name__ == '__main__':
    main()

