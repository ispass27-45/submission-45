#include "PeerUtils.cuh"
#include <hip/amd_detail/amd_hip_runtime.h>
#include <iostream>
#include <vector>

#include "CudaUtils.cuh"

std::vector<hipGraphNode_t> get_current_capture_dependencies(hipStream_t s) {
    hipStreamCaptureStatus status;
    hipGraphNode_t* depNodes = nullptr;
    size_t numDeps = 0;

    hipError_t err = hipStreamGetCaptureInfo_v2(s, &status, nullptr, nullptr, ((const hipGraphNode_t**)&depNodes), &numDeps);

    std::vector<hipGraphNode_t> deps;
    if (err == hipSuccess && numDeps > 0 && depNodes) {
        deps.assign(depNodes, depNodes + numDeps);
    }
    return deps;
}

static void launch(hipFunction_t kernel, dim3 grid, dim3 block, void** args, uint32_t args_size, hipStream_t s) {
#if 0

    HipCheckErrorModNoSync;
    std::vector<hipGraphNode_t> deps_before = get_current_capture_dependencies(s);
    std::cout << "[P2P] Dependencies before launch: " << deps_before.size() << std::endl;

    HipCheckErrorModNoSync;

    hipLaunchConfig_t config = {
        .gridDim       = dim3(grid.x, grid.y, grid.z),
        .blockDim      = dim3(block.x, block.y, block.z),
        .dynamicSmemBytes = 0,
        .stream        = s,
        .attrs          = nullptr,
        .numAttrs       = 0,
    };

    hipError_t launchResult = hipLaunchKernelEx(&config, kernel, args);

    if (launchResult != hipSuccess) {
        std::cerr << "Failed to launch kernel: " << launchResult << "\n";
        HipCheckErrorModNoSync;
        return;
    }

	if (0) {

		hipError_t err = hipStreamUpdateCaptureDependencies(s,
		  nullptr,
		  0,
		  hipStreamAddCaptureDependencies
		);

		HipCheckErrorModNoSync;

		if (err != hipSuccess) {
			std::cerr << "[P2P] WARNING: hipStreamUpdateCaptureDependencies failed: " << hipGetErrorString(err) << "\n";
		} else {
			std::cout << "[P2P] Capture dependencies updated\n";
		}

		hipStreamCaptureStatus status;
		hipGraph_t captured_graph		  = nullptr;
		hipGraphNode_t* deps_after_array = nullptr;
		size_t numDeps_after			  = 0;

		err = hipStreamGetCaptureInfo_v2(s,
		  &status,
		  nullptr,
		  &captured_graph,
		  (const hipGraphNode_t**)&deps_after_array,
		  &numDeps_after);

		if (err != hipSuccess) {
			std::cerr << "[P2P] ERROR: Failed to get capture info: " << hipGetErrorString(err) << "\n";
			return;
		}

		std::cout << "[P2P] Capture status: " << (status == hipStreamCaptureStatusActive ? "ACTIVE" : "INACTIVE") << "\n";
		std::cout << "[P2P] Current capture dependencies: " << numDeps_after << "\n";

		std::vector<hipGraphNode_t> deps_after;
		if (numDeps_after > 0 && deps_after_array) {
			deps_after.assign(deps_after_array, deps_after_array + numDeps_after);
		}

		if (captured_graph) {
			size_t numNodes = 0;
			err				= hipGraphGetNodes(captured_graph, nullptr, &numNodes);

			if (err == hipSuccess && numNodes > 0) {
				std::vector<hipGraphNode_t> all_nodes(numNodes);
				err = hipGraphGetNodes(captured_graph, all_nodes.data(), &numNodes);

				if (err == hipSuccess) {
					std::cout << "[P2P] Graph now contains " << numNodes << " total nodes\n";

					if (!all_nodes.empty()) {
						hipGraphNode_t latest_node = all_nodes.back();
						hipGraphNodeType nodeType;

						err = hipGraphNodeGetType(latest_node, &nodeType);
						if (err == hipSuccess && nodeType == hipGraphNodeTypeKernel) {
							std::cout << "[P2P] Latest node is a KERNEL node\n";

							if (!deps_before.empty()) {
								std::cout << "[P2P] Adding explicit dependencies from " << deps_before.size() << " predecessor nodes\n";
								HipCheckErrorModNoSync;
								err = hipGraphAddDependencies(captured_graph,
								  deps_before.data(),
								  &latest_node,
								  deps_before.size()
								);
								HipCheckErrorModNoSync;
								if (err != hipSuccess) {
									std::cerr << "[P2P] ERROR: Failed to add dependencies: " << hipGetErrorString(err) << "\n";
								} else {
									std::cout << "[P2P] Dependencies added successfully\n";
								}
							}
						}
					}
				}
			}
		}
	}

	std::cout << "[P2P] P2P kernel launch in graph capture complete\n";
	HipCheckErrorModNoSync;
#endif
}

namespace FIDESlib {
void pollingKernel(TimelineSemaphore* gpu1_complete_flag, uint64_t value, hipStream_t s) {
    return;
    if (1 || !is_stream_being_captured(s)) {

        hostpin_polling_kernel<<<1, 32, 0, s>>>(gpu1_complete_flag, value);
    } else if (0) {
        if (0) {
            void* args[] = { &gpu1_complete_flag, &value };

            hipFunction_t kernel;
            HipCheckErrorModNoSync;
            HIP_CHECK(hipGetFuncBySymbol(&kernel, (const void*)&p2p_polling_kernel));

            launch(kernel, 1, 32, args, 2, s);
        }
    } else {

        hipStreamCaptureStatus capture_status;
        hipGraph_t capturing_graph;
        const hipGraphNode_t* deps;
        size_t dep_count;

        HIP_CHECK(hipStreamGetCaptureInfo_v2(s, &capture_status, nullptr, &capturing_graph, &deps, &dep_count));

        hipKernelNodeParams kernel_params = { 0 };
        kernel_params.func = (void*)p2p_polling_kernel;
        kernel_params.gridDim = { 1, 1, 1 };
        kernel_params.blockDim = { 32, 1, 1 };
        kernel_params.sharedMemBytes = 0;

        void* args[] = { &gpu1_complete_flag, &value };
        kernel_params.kernelParams = args;
        kernel_params.extra = nullptr;

        hipGraphNode_t peer_kernel_node;
        HIP_CHECK(hipGraphAddKernelNode(&peer_kernel_node,
            capturing_graph,
            deps,
            dep_count,
              &kernel_params));

        hipLaunchAttributeValue attr_value;
        attr_value.memSyncDomain = hipLaunchMemSyncDomainRemote;

        HIP_CHECK(hipGraphKernelNodeSetAttribute(peer_kernel_node, hipLaunchAttributeMemSyncDomain, &attr_value));

        HIP_CHECK(hipStreamUpdateCaptureDependencies(s, &peer_kernel_node, 1, 1));
    }
}

__global__ void notify_kernel_hostpin(TimelineSemaphore* gpu_complete_flag, uint64_t value) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_fetch_max(reinterpret_cast<unsigned long long*>(&gpu_complete_flag->value), value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);

    }
}

void notifyKernel(TimelineSemaphore* gpu1_complete_flag, uint64_t value, hipStream_t s) {
    return;
    if (1 || !is_stream_being_captured(s)) {
        notify_kernel_hostpin<<<1, 32, 0, s>>>(gpu1_complete_flag, value);

    } else if (1) {
        void* args[] = { &gpu1_complete_flag, &value };

        hipFunction_t kernel;
        HipCheckErrorModNoSync;
        HIP_CHECK(hipGetFuncBySymbol(&kernel, (const void*)&notify_kernel));

        launch(kernel, 1, 32, args, 2, s);
    } else {

        hipStreamCaptureStatus capture_status;
        hipGraph_t capturing_graph;
        const hipGraphNode_t* deps;
        size_t dep_count;

        HIP_CHECK(hipStreamGetCaptureInfo_v2(s, &capture_status, nullptr, &capturing_graph, &deps, &dep_count));

        hipKernelNodeParams kernel_params = { 0 };
        kernel_params.func = (void*)notify_kernel;
        kernel_params.gridDim = { 1, 1, 1 };
        kernel_params.blockDim = { 32, 1, 1 };
        kernel_params.sharedMemBytes = 0;

        void* args[] = { &gpu1_complete_flag, &value };
        kernel_params.kernelParams = args;
        kernel_params.extra = nullptr;

        hipGraphNode_t peer_kernel_node;
        HIP_CHECK(hipGraphAddKernelNode(&peer_kernel_node,
            capturing_graph,
            deps,
            dep_count,
              &kernel_params));

        hipLaunchAttributeValue attr_value;
        attr_value.memSyncDomain = hipLaunchMemSyncDomainRemote;

        HIP_CHECK(hipGraphKernelNodeSetAttribute(peer_kernel_node, hipLaunchAttributeMemSyncDomain, &attr_value));

        HIP_CHECK(hipStreamUpdateCaptureDependencies(s, &peer_kernel_node, 1, 1));
    }
}

__global__ void p2p_polling_kernel(volatile uint32_t* completion_flag, uint32_t value) {
    if (threadIdx.x == 0) {
        while (*completion_flag < value) {

        }
    }
}

__global__ void hostpin_polling_kernel(TimelineSemaphore* completion_flag, uint64_t value) {
    if (threadIdx.x == 0) {

        while (__hip_atomic_load(&completion_flag->value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < value) {
        }
        __threadfence_system();

    }
}

bool is_stream_being_captured(hipStream_t stream) {
    hipStreamCaptureStatus capture_status;
    HIP_CHECK(hipStreamGetCaptureInfo_v2(stream, &capture_status, nullptr, nullptr, nullptr, nullptr));

    return capture_status == hipStreamCaptureStatusActive;
}

void verify_all_streams_joined(hipStream_t main_stream) {

    hipStreamCaptureStatus status;
    HIP_CHECK(hipStreamIsCapturing(main_stream, &status));

    if (status == hipStreamCaptureStatusActive) {
        printf("Still capturing - about to end capture\n");

        hipGraph_t capturing_graph;
        HIP_CHECK(hipStreamGetCaptureInfo_v2(main_stream, &status, NULL, &capturing_graph, NULL, NULL));

        size_t num_nodes;
        HIP_CHECK(hipGraphGetNodes(capturing_graph, NULL, &num_nodes));

        printf("Current nodes in capturing graph: %zu\n", num_nodes);

    }
}

const char* getNodeTypeName(hipGraphNodeType type) {
    switch (type) {
    case hipGraphNodeTypeKernel: return "Kernel";
    case hipGraphNodeTypeMemcpy: return "Memcpy";
    case hipGraphNodeTypeMemset: return "Memset";
    case hipGraphNodeTypeHost: return "Host";
    case hipGraphNodeTypeGraph: return "Graph";
    case hipGraphNodeTypeEmpty: return "Empty";
    case hipGraphNodeTypeWaitEvent: return "WaitEvent";
    case hipGraphNodeTypeEventRecord: return "EventRecord";
    default: return "Unknown";
    }
}

void printGraphDependencies(hipGraph_t graph, const char* name) {
    printf("\n================== GRAPH: %s ==================\n", name);

    size_t num_nodes;
    HIP_CHECK(hipGraphGetNodes(graph, NULL, &num_nodes));

    if (num_nodes == 0) {
        printf("⚠ Graph is empty (0 nodes)\n\n");
        return;
    }

    std::vector<hipGraphNode_t> nodes(num_nodes);
    HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &num_nodes));

    printf("Total nodes: %zu\n\n", num_nodes);

    std::map<uintptr_t, size_t> node_to_idx;
    for (size_t i = 0; i < num_nodes; i++) {
        node_to_idx[(uintptr_t)nodes[i]] = i;
    }

    for (size_t i = 0; i < num_nodes; i++) {
        hipGraphNodeType type;
        HIP_CHECK(hipGraphNodeGetType(nodes[i], &type));

        size_t num_incoming;
        HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], NULL, &num_incoming));

        size_t num_outgoing;

        HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], NULL, &num_outgoing));

        printf("Node[%zu]: %s | Incoming: %zu | Outgoing: %zu\n", i, getNodeTypeName(type), num_incoming, num_outgoing);

        if (num_incoming > 0) {
            std::vector<hipGraphNode_t> deps(num_incoming);
            HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], deps.data(), &num_incoming));

            printf("  ← Depends on: ");
            for (size_t j = 0; j < num_incoming; j++) {
                printf("[%zu]", node_to_idx[(uintptr_t)deps[j]]);
                if (j < num_incoming - 1)
                    printf(", ");
            }
            printf("\n");
        }

        if (num_outgoing > 0) {
            std::vector<hipGraphNode_t> dependents(num_outgoing);
            HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], dependents.data(), &num_outgoing));

            printf("  → Used by: ");
            for (size_t j = 0; j < num_outgoing; j++) {
                printf("[%zu]", node_to_idx[(uintptr_t)dependents[j]]);
                if (j < num_outgoing - 1)
                    printf(", ");
            }
            printf("\n");
        }

        if (type == hipGraphNodeTypeKernel) {
            hipKernelNodeParams params = {};
            HIP_CHECK(hipGraphKernelNodeGetParams(nodes[i], &params));
            printf("  Kernel: Grid(%u,%u,%u) Block(%u,%u,%u) Shared=%u\n",
                params.gridDim.x,
                params.gridDim.y,
                params.gridDim.z,
                params.blockDim.x,
                params.blockDim.y,
                params.blockDim.z,
                params.sharedMemBytes);
        }
    }

    printf("\n--- ANALYSIS ---\n");

    printf("Source nodes (no dependencies): ");
    int source_count = 0;
    for (size_t i = 0; i < num_nodes; i++) {
        size_t num_deps;
        HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], NULL, &num_deps));
        if (num_deps == 0) {
            printf("[%zu] ", i);
            source_count++;
        }
    }
    printf("(count: %d)\n", source_count);

    printf("Sink nodes (no dependents): ");
    int sink_count = 0;
    for (size_t i = 0; i < num_nodes; i++) {
        size_t num_dependents;
        HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], NULL, &num_dependents));
        if (num_dependents == 0) {
            printf("[%zu] ", i);
            sink_count++;
        }
    }
    printf("(count: %d)\n", sink_count);

    printf("Unjoined work check: ");
    bool all_connected = true;
    for (size_t i = 0; i < num_nodes; i++) {
        size_t num_deps;
        size_t num_dependents = 0;
        HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], NULL, &num_deps));

        if (num_deps == 0 && num_dependents == 0 && num_nodes > 1) {
            printf("\n⚠ WARNING: Node[%zu] is ORPHANED (isolated)!", i);
            all_connected = false;
        }
    }
    if (all_connected) {
        printf("✓ All nodes connected properly");
    }

    printf("\nGraph ready for EndCapture: %s\n", (source_count > 0 && sink_count > 0) ? "✓ YES" : "✗ NO");
    printf("================================================\n\n");
}

bool pathExists(hipGraphNode_t source, hipGraphNode_t sink, const std::vector<hipGraphNode_t>& all_nodes, std::set<uintptr_t>& visited) {
    if ((uintptr_t)source == (uintptr_t)sink)
        return true;

    visited.insert((uintptr_t)source);

    size_t num_dependents;
    HIP_CHECK(hipGraphNodeGetDependentNodes(source, NULL, &num_dependents));

    if (num_dependents > 0) {
        std::vector<hipGraphNode_t> dependents(num_dependents);
        HIP_CHECK(hipGraphNodeGetDependentNodes(source, dependents.data(), &num_dependents));

        for (auto& dep : dependents) {
            if (visited.find((uintptr_t)dep) == visited.end()) {
                if (pathExists(dep, sink, all_nodes, visited)) {
                    return true;
                }
            }
        }
    }

    return false;
}

void printGraphDependencies2(hipGraph_t graph, const char* name) {
    printf("\n================== GRAPH: %s ==================\n", name);

    size_t num_nodes;
    HIP_CHECK(hipGraphGetNodes(graph, NULL, &num_nodes));

    if (num_nodes == 0) {
        printf("⚠ Graph is empty (0 nodes)\n\n");
        return;
    }
    HipCheckErrorModNoSync;

    std::vector<hipGraphNode_t> nodes(num_nodes);
    HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &num_nodes));

    printf("Total nodes: %zu\n\n", num_nodes);

    std::map<uintptr_t, size_t> node_to_idx;
    for (size_t i = 0; i < num_nodes; i++) {
        node_to_idx[(uintptr_t)nodes[i]] = i;
    }

    HipCheckErrorModNoSync;

    for (size_t i = 0; i < num_nodes; i++) {
        hipGraphNodeType type;
        HIP_CHECK(hipGraphNodeGetType(nodes[i], &type));
        HipCheckErrorModNoSync;
        size_t num_incoming;
        HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], NULL, &num_incoming));
        HipCheckErrorModNoSync;
        size_t num_outgoing;
        HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], NULL, &num_outgoing));
        HipCheckErrorModNoSync;
        printf("Node[%zu]: %s | Incoming: %zu | Outgoing: %zu\n", i, getNodeTypeName(type), num_incoming, num_outgoing);

        if (num_incoming > 0) {
            std::vector<hipGraphNode_t> deps(num_incoming);
            HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], deps.data(), &num_incoming));
            HipCheckErrorModNoSync;
            printf("  ← Depends on: ");
            for (size_t j = 0; j < num_incoming; j++) {
                printf("[%zu]", node_to_idx[(uintptr_t)deps[j]]);
                if (j < num_incoming - 1)
                    printf(", ");
            }
            printf("\n");
        }

        if (num_outgoing > 0) {
            std::vector<hipGraphNode_t> dependents(num_outgoing);
            HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], dependents.data(), &num_outgoing));
            HipCheckErrorModNoSync;
            printf("  → Used by: ");
            for (size_t j = 0; j < num_outgoing; j++) {
                printf("[%zu]", node_to_idx[(uintptr_t)dependents[j]]);
                if (j < num_outgoing - 1)
                    printf(", ");
            }
            printf("\n");
        }

        if (type == hipGraphNodeTypeKernel) {

        }
        HipCheckErrorModNoSync;
    }

    printf("\n--- CONNECTIVITY ANALYSIS ---\n");

    std::vector<size_t> source_nodes;
    printf("Source nodes: ");
    for (size_t i = 0; i < num_nodes; i++) {
        size_t num_deps;
        HIP_CHECK(hipGraphNodeGetDependencies(nodes[i], NULL, &num_deps));
        if (num_deps == 0) {
            printf("[%zu] ", i);
            source_nodes.push_back(i);
        }
    }
    printf("(count: %zu)\n", source_nodes.size());
    HipCheckErrorModNoSync;

    std::vector<size_t> sink_nodes;
    printf("Sink nodes: ");
    for (size_t i = 0; i < num_nodes; i++) {
        size_t num_dependents;
        HIP_CHECK(hipGraphNodeGetDependentNodes(nodes[i], NULL, &num_dependents));
        if (num_dependents == 0) {
            printf("[%zu] ", i);
            sink_nodes.push_back(i);
        }
    }
    printf("(count: %zu)\n", sink_nodes.size());
    HipCheckErrorModNoSync;

    if (sink_nodes.size() > 1) {
        printf("\n⚠ MULTIPLE SINKS DETECTED (%zu sinks)\n", sink_nodes.size());
        printf("Checking if sinks are properly joined back to main stream...\n\n");

        bool all_properly_joined = true;

        for (size_t sink_idx : sink_nodes) {
            size_t num_incoming;
            HIP_CHECK(hipGraphNodeGetDependencies(nodes[sink_idx], NULL, &num_incoming));
            HipCheckErrorModNoSync;
            printf("Sink[%zu]: Has %zu incoming dependencies\n", sink_idx, num_incoming);

            std::vector<hipGraphNode_t> deps(num_incoming);
            HIP_CHECK(hipGraphNodeGetDependencies(nodes[sink_idx], deps.data(), &num_incoming));
            HipCheckErrorModNoSync;
            printf("  Depends on: ");
            for (size_t i = 0; i < num_incoming; i++) {
                printf("[%zu]", node_to_idx[(uintptr_t)deps[i]]);
                if (i < num_incoming - 1)
                    printf(", ");
            }
            printf("\n");

            std::set<uintptr_t> visited;
            for (auto& source_idx : source_nodes) {
                std::set<uintptr_t> temp_visited;
                if (pathExists(nodes[source_idx], nodes[sink_idx], nodes, temp_visited)) {
                    printf("  ✓ Path exists from Source[%zu] to Sink[%zu]\n", source_idx, sink_idx);
                } else {
                    printf("  ✗ NO path from Source[%zu] to Sink[%zu] - ORPHANED!\n", source_idx, sink_idx);
                    all_properly_joined = false;
                }
            }
            HipCheckErrorModNoSync;
        }

        printf("\n");
        if (all_properly_joined) {
            printf("✓ All sinks properly joined back to sources (stream fork/join is valid)\n");
        } else {
            printf("✗ Some sinks are orphaned (unjoined work detected)\n");
        }
    }

    printf("\nCycle detection: Checking for circular dependencies...\n");
    bool has_cycle = false;

    for (size_t i = 0; i < num_nodes; i++) {
        std::set<uintptr_t> visited;
        if (pathExists(nodes[i], nodes[i], nodes, visited) && visited.size() > 1) {
            printf("✗ CYCLE DETECTED at Node[%zu]\n", i);
            has_cycle = true;
        }
    }

    if (!has_cycle) {
        printf("✓ No cycles detected\n");
    }
    HipCheckErrorModNoSync;
    printf("\n--- VERDICT ---\n");
    bool graph_valid = (source_nodes.size() > 0) && (!has_cycle) && (sink_nodes.size() > 0);

    printf("Graph ready for EndCapture: %s\n", graph_valid ? "✓ YES" : "✗ NO");
    printf("================================================\n\n");
}

__global__ void p2p_transfer_1d(const float* src, float* dst, size_t n) {

    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    size_t n4 = n / 4;
    for (size_t i = idx; i < n4; i += stride) {
        reinterpret_cast<float4*>(dst)[i] = reinterpret_cast<const float4*>(src)[i];
    }

    size_t base = n4 * 4;
    for (size_t i = base + idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

void transferKernel(float* src, float* dst, size_t elems, hipStream_t s, int src_dev, int dst_dev, size_t involved_sm) {

    if (is_stream_being_captured(s)) {
        hipGraph_t _capturing_graph;
        hipStreamCaptureStatus _capture_status;
        const hipGraphNode_t* _deps;
        size_t _dep_count;
        HIP_CHECK(hipStreamGetCaptureInfo_v2(s, &_capture_status, nullptr, &_capturing_graph, &_deps, &_dep_count));

        hipGraphNode_t copy_0to1;
        hipMemcpy3DParms memcpyParams = { 0 };

        memset(&memcpyParams, 0, sizeof(memcpyParams));
        memcpyParams.srcArray = NULL;
        memcpyParams.srcPos = make_hipPos(0, 0, 0);
        memcpyParams.srcPtr = make_hipPitchedPtr(src, elems * sizeof(float), elems * sizeof(float), 1);

        memcpyParams.dstArray = NULL;
        memcpyParams.dstPos = make_hipPos(0, 0, 0);
        memcpyParams.dstPtr = make_hipPitchedPtr(dst, elems * sizeof(float), elems * sizeof(float), 1);
        memcpyParams.extent = make_hipExtent(elems * sizeof(float), 1, 1);
        memcpyParams.kind = hipMemcpyDefault;

        HIP_CHECK(hipGraphAddMemcpyNode(&copy_0to1, _capturing_graph, _deps, _dep_count, &memcpyParams));

        HIP_CHECK(hipStreamUpdateCaptureDependencies(s, &copy_0to1, 1, 1));

    } else if (!is_stream_being_captured(s)) {

        HIP_CHECK(hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, elems * sizeof(float), s));
    } else if (1) {
        HipCheckErrorModNoSync;
        void* args[] = { &src, &dst, &elems };

        hipFunction_t kernel;
        HipCheckErrorModNoSync;
        HIP_CHECK(hipGetFuncBySymbol(&kernel, (const void*)&p2p_transfer_1d));
        HipCheckErrorModNoSync;

        launch(kernel, involved_sm, 128, args, 3, s);
        HipCheckErrorModNoSync;
    } else {

        hipStreamCaptureStatus capture_status;
        hipGraph_t capturing_graph;
        const hipGraphNode_t* deps;
        size_t dep_count;

        HIP_CHECK(hipStreamGetCaptureInfo_v2(s, &capture_status, nullptr, &capturing_graph, &deps, &dep_count));

        hipKernelNodeParams kernel_params = { 0 };
        kernel_params.func = (void*)p2p_transfer_1d;
        kernel_params.gridDim = { (uint32_t)involved_sm, 1, 1 };
        kernel_params.blockDim = { 128, 1, 1 };
        kernel_params.sharedMemBytes = 0;

        void* args[] = { &src, &dst, &elems };
        kernel_params.kernelParams = args;
        kernel_params.extra = nullptr;

        hipGraphNode_t peer_kernel_node;
        HIP_CHECK(hipGraphAddKernelNode(&peer_kernel_node,
            capturing_graph,
            deps,
            dep_count,
              &kernel_params));

        hipLaunchAttributeValue attr_value;
        attr_value.memSyncDomain = hipLaunchMemSyncDomainRemote;

        HIP_CHECK(hipGraphKernelNodeSetAttribute(peer_kernel_node, hipLaunchAttributeMemSyncDomain, &attr_value));

        HIP_CHECK(hipStreamUpdateCaptureDependencies(s, &peer_kernel_node, 1, 1));
    }
}

__global__ void notify_kernel(volatile uint32_t* gpu_complete_flag, uint32_t value) {
    if (threadIdx.x == 0) {
        *gpu_complete_flag = value;
        __threadfence_system();
    }
}
}
