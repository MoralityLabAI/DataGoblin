#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#ifdef DG_XDNA_NATIVE
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#ifndef DG_XDNA_UAPI_HEADER
#define DG_XDNA_UAPI_HEADER <drm/amdxdna_accel.h>
#endif
#include DG_XDNA_UAPI_HEADER
#endif

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr,"usage: %s /dev/accel/accelN\n",argv[0]); return 2; }
#ifndef DG_XDNA_NATIVE
    fprintf(stderr,"BLOCKED: build with DG_XDNA_NATIVE and the host XDNA UAPI header\n");
    return 77;
#else
    int fd = open(argv[1], O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) { perror("open accelerator"); return 1; }
    struct stat st;
    char path[128], driver[512];
    if (fstat(fd,&st) || !S_ISCHR(st.st_mode)) {
        fprintf(stderr,"not a character device\n"); close(fd); return 1;
    }
    snprintf(path,sizeof(path),"/sys/dev/char/%u:%u/device/driver",major(st.st_rdev),minor(st.st_rdev));
    ssize_t n = readlink(path,driver,sizeof(driver)-1);
    if (n < 0 || (size_t)n >= sizeof(driver)-1) {
        fprintf(stderr,"cannot establish driver identity\n"); close(fd); return 1;
    }
    driver[n]='\0';
    const char *name=strrchr(driver,'/');
    if (!name || strcmp(name+1,"amdxdna")) {
        fprintf(stderr,"not an amdxdna device\n"); close(fd); return 1;
    }
    struct amdxdna_drm_query_firmware_version fw = {0};
    struct amdxdna_drm_get_info info = {0};
    info.param = DRM_AMDXDNA_QUERY_FIRMWARE_VERSION;
    info.buffer_size = sizeof(fw);
    info.buffer = (uintptr_t)&fw;
    if (ioctl(fd,DRM_IOCTL_AMDXDNA_GET_INFO,&info) < 0) {
        perror("GET_INFO firmware version"); close(fd); return 1;
    }
    close(fd);
    if (info.buffer_size < sizeof(fw)) { fprintf(stderr,"short firmware reply\n"); return 1; }
    printf("{\"backend\":\"amdxdna\",\"firmware\":\"%u.%u.%u.%u\",\"executed_kernel\":false}\n",fw.major,fw.minor,fw.patch,fw.build);
    return 0;
#endif
}
