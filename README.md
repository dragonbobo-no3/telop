conda create -n telop python=3.10
conda activate telop
pip install -r requirements.txt

sudo usermod -aG plugdev $USER
sudo nano /etc/udev/rules.d/51-android.rules
SUBSYSTEM=="usb", ATTR{idVendor}=="18d1", MODE="0666", GROUP="plugdev"
sudo udevadm control --reload-rules
sudo service udev restart

# install adb and add to env
export ADB_HOME=$HOME/adb/platform-tools
export PATH=$PATH:$ADB_HOME

adb devices
adb reverse tcp:8082 tcp:8082

python teleop_piper.py