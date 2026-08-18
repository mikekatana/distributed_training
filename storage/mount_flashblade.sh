#!/usr/bin/env bash
# Mount a FlashBlade//S filesystem over NFSv3 with RDMA (RoCEv2) on a GPU node.
#
# Requirements (sources in README "Storage notes"):
#   Array : FlashBlade//S (//S100/S200/S500[R2]), Purity//FB >= 4.3.4, and NFSv3
#           enabled on the filesystem — RDMA is NFSv3 / IPv4 only (no v4.1).
#   Client: ConnectX-5 or newer NIC, MOFED/DOCA-OFED (inbox drivers have ECMP
#           source-port issues with FlashBlade), kernel >= 5.4, rpcrdma module,
#           bare metal. No LACP/bonding on the RDMA ports; one IP per port,
#           each on its own VLAN/subnet; MTU 9000 end-to-end; lossless RoCEv2
#           fabric (PFC + ECN + DCBX).
#   Sanity: rping between each client interface and each data VIP first.
#
# Usage:  FB_DATA_VIP=192.0.2.10 FB_EXPORT=/training ./storage/mount_flashblade.sh
set -euo pipefail

FB_DATA_VIP=${FB_DATA_VIP:?set FB_DATA_VIP to a FlashBlade data VIP}
FB_EXPORT=${FB_EXPORT:=/training}
MOUNT_POINT=${MOUNT_POINT:=/mnt/flashblade}

sudo modprobe rpcrdma
sudo mkdir -p "$MOUNT_POINT"

# NFSv3 over RDMA (RPC-over-RDMA port 20049; rsize/wsize negotiate to 524288).
# nconnect=16 is the Pure recommendation for DGX-class nodes (minimum 8).
# Connection budget: clients x initiator_ports x nconnect < blades x 1000.
sudo mount -t nfs \
  -o vers=3,proto=rdma,port=20049,nconnect=16,hard \
  "$FB_DATA_VIP:$FB_EXPORT" "$MOUNT_POINT"

# DGX SuperPOD-validated variant — spreads the 16 transports across two data
# VIPs; requires Linux NFS multipathing (LNMP) or the Pure Aggregate Client:
# sudo mount -t nfs \
#   -o vers=3,proto=rdma,nconnect=16,remoteports="$FB_DATA_VIP~$FB_DATA_VIP2" \
#   "$FB_DATA_VIP:$FB_EXPORT" "$MOUNT_POINT"

# TCP fallback if RDMA is unavailable:
# sudo mount -t nfs -o vers=3,proto=tcp,nconnect=16,hard \
#   "$FB_DATA_VIP:$FB_EXPORT" "$MOUNT_POINT"

echo "--- mount verification (expect proto=rdma,port=20049) ---"
nfsstat -m | grep -A 2 "$MOUNT_POINT" || mount | grep "$MOUNT_POINT"

echo "--- quick write test (4 GiB) ---"
dd if=/dev/zero of="$MOUNT_POINT/.mount_test" bs=1M count=4096 oflag=direct conv=fsync 2>&1 | tail -1
rm -f "$MOUNT_POINT/.mount_test"
