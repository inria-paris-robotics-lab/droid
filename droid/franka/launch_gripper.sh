source ~/anaconda3/etc/profile.d/conda.sh
conda activate polymetis-local
pkill -9 gripper
if [ "$1" == "franka_hand" ]; then
        pkill -9 franka_hand_cl
        launch_gripper.py gripper=franka_hand gripper.executable_cfg.robot_ip=$2
else
        chmod a+rw /dev/ttyUSB0
        launch_gripper.py gripper=robotiq_2f gripper.comport=/dev/ttyUSB0
fi
