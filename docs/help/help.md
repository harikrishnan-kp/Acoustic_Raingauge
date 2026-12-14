## GENERAL
* OS installation is crucial, as any errors during this stage can have serious consequences.
* The error when building WiringPi library often occurs due to missing packages or files in the Linux system. This may happen during the OS installation or if the file system wasn’t updated properly during a system update.if so,
    * try reinstalling OS
    * if make is present in system (installing make)
        https://www.makeuseof.com/how-to-fix-make-command-not-found-error-ubuntu/
* if there is an error like "error writing to file -write (28:no space left on device)"
    * check how much space is left on your partitions using command
        * df -h
    * check what makes the memory full.
        * It could be a service spamming the log with errors.check this usinng the command
            * sudo du -sh /var/log/*
        * if syslogs is the cause of memory fill.then remove it using the following command
            * sudo truncate -s 0 /var/log/syslog
    * then free up some space by removing unnecessary data or packages       
* Raspberry Pi 4 Model B uses BCM2711 Broadcom chip
    * Processor: Quad-core Cortex-A72 (ARM v8) 64-bit SoC @ 1.5 GHz.

    * Memory: Accesses up to 8GB LPDDR4-2400 SDRAM (depending on model)

    * Caches: 32kB data + 48kB instruction L1 cache per core. 1MB L2 cache.
    * [BCM2711 datasheet](BCM2711-datasheet.pdf)

## PERIPHERALS
* Default state of gpio pins in raspberry pi : https://roboticsbackend.com/raspberry-pi-gpios-default-state/

## NETWORKS
* how to ON/OFF ethernet/wlan: https://stackoverflow.com/questions/23487728/ethernet-disabling-in-raspberry-pi
* issue: IP V4 is not assigning to ethernet(V6 is present): https://www.freshblurbs.com/blog/2022/08/07/fix-eth0-rpi-ubuntu.html
* Add wifi credentials and ethernet details to the existing system
    * sudo vim  /etc/netplan/50-cloud-init.yaml
    * Add the following content to the file (use Vim editor to make sure consistent indentation)
``` bash
network:
    ethernets:
        eth0:
            dhcp4: true
            optional: true
    version: 2
    wifis:
        wlan0:
            dhcp4: true
            optional: true
            access-points:
                "wifi_name":
                        password: "password"

 ``` 	

    * Then run ,to know if it is working
	    * sudo netplan generate
        * sudo netplan apply	

## REMOTE ACCESS
Follow the instructions on [Zerotier for Raspberry Pi Tutorial](https://pimylifeup.com/raspberry-pi-zerotier/). Go to  [Zerotier](https://my.zerotier.com/) platform and login with the credentials shared via email/open project to monitor/connect to device IPs. 

