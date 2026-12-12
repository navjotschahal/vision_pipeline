"""ROS 1 without a ROS install: the master API and TCPROS in the standard library.

This PC runs Ubuntu 22.04 and Python >= 3.11, where ROS 1 does not install; robots such
as the Franka still run franka_ros (ROS 1) on their own NUC. These modules speak the wire
protocols directly: ``tcpros`` (framing, publisher lookup, a JointState subscriber),
``messages`` (decoding any message from the definition its publisher sends, encoders for
the messages we publish), ``node`` (a subscriber for any type and a publisher).
"""
