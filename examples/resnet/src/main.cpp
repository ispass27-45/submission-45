#include <iostream>
#include <unistd.h>
#include "utils.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define GREEN_TEXT "\033[1;32m"
#define RED_TEXT "\033[1;31m"
#define RESET_COLOR "\033[0m"

#include "controller.hpp"
#include "experiments.hpp"
#include "args.hpp"

uint32_t read_ring_dim() {
	char* env = getenv("FIDESLIB_RING_DIM");
	if (env && env[0] != '\0') {
		return std::atoi(env);
	}
	else {
		return 16;
	}
}

int main(int argc, char* argv[]) {

	args program_args = check_arguments(argc, argv);

	resnet resnet_controller;

	std::cout << "----- ResNet-20 Experiment " << program_args.context_index << " -----" << std::endl;

	experiment_settings settings = get_experiment_settings(program_args.context_index);
	settings.verbose = program_args.verbose;
	settings.log_ring_dim = read_ring_dim();

	std::cout << "Ring dimension set to: " << (1 << settings.log_ring_dim) << std::endl;

	resnet_controller.generate_context(settings);

	resnet_controller.generate_rotations(settings);

	resnet_controller.generate_bootstrapping(settings);

	resnet_controller.load_context();

	 if (program_args.input_filename.empty()) {
        program_args.input_filename = "../inputs/luis.png";
        if (program_args.verbose) std::cout << "You did not set any input, I use " << GREEN_TEXT << "../inputs/luis.png" << RESET_COLOR << "." << std::endl;
    } else {
        if (program_args.verbose) std::cout << "I am going to encrypt and classify " << GREEN_TEXT << program_args.input_filename << RESET_COLOR << "." << std::endl;
    }

	auto class_index = resnet_controller.execute_resnet_inference(program_args.input_filename);

	std::cout << "The input image is classified as " << GREEN_TEXT << get_class(class_index) << RESET_COLOR << std::endl;
}
