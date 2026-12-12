#!/usr/bin/env python3
"""Forward ROS 1 joint states to the camera PC as UDP JSON datagrams. Read-only.

Run this on the robot PC, the one with the ROS master and franka_ros, for example:

    source /opt/ros/noetic/setup.bash
    python3 ros1_joint_state_bridge.py --to figueroa-lab1:50555 \\
        right=/franka_right/franka_state_controller/joint_states \\
        left=/franka_left/franka_state_controller/joint_states

Each ARM=TOPIC pair subscribes to a sensor_msgs/JointState topic and sends at most
--rate datagrams per second for that arm. The script only subscribes; it never
publishes to ROS and never commands the robot. It needs only rospy and sensor_msgs.
It deliberately does not import vision_pipeline: it has to run under the robot PC's own
Python (3.8 on Noetic). The datagram format is documented in
vision_pipeline/calibration/joint_state_udp.py, and the two must stay in step.
"""

import argparse
import json
import socket
import sys
import time

MESSAGE_VERSION = 1


def parse_pair(text):
    arm, sep, topic = text.partition("=")
    if not sep or not arm or not topic:
        raise argparse.ArgumentTypeError(f"expected ARM=TOPIC, got {text!r}")
    return arm, topic


def parse_address(text):
    host, sep, port = text.rpartition(":")
    if not sep or not host:
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got {text!r}")
    return host, int(port)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--to", type=parse_address, required=True, help="camera PC HOST:PORT")
    parser.add_argument("--rate", type=float, default=50.0, help="max datagrams/s per arm")
    parser.add_argument("pairs", nargs="+", type=parse_pair, metavar="ARM=TOPIC")
    args, _ = parser.parse_known_args(rospy_argv_filtered())

    import rospy
    from sensor_msgs.msg import JointState

    rospy.init_node("joint_state_udp_bridge", anonymous=True, disable_signals=False)
    address = (socket.gethostbyname(args.to[0]), args.to[1])
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    period = 1.0 / args.rate if args.rate > 0 else 0.0
    last_sent = {}
    seq = {}
    counts = {}

    def make_callback(arm):
        def callback(msg):
            now = time.monotonic()
            if now - last_sent.get(arm, -1e9) < period:
                return
            last_sent[arm] = now
            seq[arm] = seq.get(arm, 0) + 1
            velocity = list(msg.velocity) if len(msg.velocity) == len(msg.position) else []
            payload = {
                "v": MESSAGE_VERSION,
                "arm": arm,
                "seq": seq[arm],
                "stamp": msg.header.stamp.to_sec(),
                "names": list(msg.name),
                "q": list(msg.position),
                "dq": velocity,
            }
            try:
                sock.sendto(json.dumps(payload, separators=(",", ":")).encode(), address)
                counts[arm] = counts.get(arm, 0) + 1
            except OSError as error:
                rospy.logwarn_throttle(5.0, f"send to {address[0]}:{address[1]} failed: {error}")

        return callback

    for arm, topic in args.pairs:
        rospy.Subscriber(topic, JointState, make_callback(arm), queue_size=1, tcp_nodelay=True)
        rospy.loginfo("%s <- %s", arm, topic)
    rospy.loginfo("sending to %s:%d at <= %.0f Hz per arm", address[0], address[1], args.rate)

    while not rospy.is_shutdown():
        time.sleep(5.0)
        if not rospy.is_shutdown():
            summary = ", ".join(f"{arm} {counts.get(arm, 0)}" for arm, _ in args.pairs)
            rospy.loginfo("datagrams sent so far: %s", summary)
            for arm, topic in args.pairs:
                if counts.get(arm, 0) == 0:
                    rospy.logwarn(
                        "%s: nothing received yet on %s (rostopic hz %s)", arm, topic, topic
                    )


def rospy_argv_filtered():
    # Drop ROS remapping arguments (name:=value) that roslaunch may append.
    return [arg for arg in sys.argv[1:] if ":=" not in arg]


if __name__ == "__main__":
    main()
