# The lab machine moves between two Wi-Fi access points and its address changes with them: print the one that answers now.
# HostKeyAlias makes ssh check that it is the same machine at either address.
lab_ip(){ for i in $LAB_IP LAB_ADDRESS LAB_ADDRESS; do nc -z -G 4 $i 22 >/dev/null 2>&1 && { echo $i; return; }; done; echo LAB_ADDRESS; }
SSHO="-o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=LAB_ADDRESS -o ServerAliveInterval=10 -o ServerAliveCountMax=3"
