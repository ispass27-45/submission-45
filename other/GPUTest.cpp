#include <hip/hip_runtime.h>
#include <iostream>

int main() {
	int deviceCount, device;
	int gpuDeviceCount = 0;
	hipDeviceProp_t properties;
	hipError_t hipResultCode = hipGetDeviceCount(&deviceCount);
	if (hipResultCode != hipSuccess)
		deviceCount = 0;

	for (device = 0; device < deviceCount; ++device) {
		std::ignore = hipGetDeviceProperties(&properties, device);
		if (properties.major != 9999) {
			++gpuDeviceCount;
			printf("GPU %d: %s\n", device, properties.name);
		}
	}
	printf("%d GPU device(s) found\n", gpuDeviceCount);

	if (gpuDeviceCount > 0)
		return 0;
	else
		return 1;
}
