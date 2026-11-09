#include "ParametrizedTest.cuh"

class GlobalEnv : public ::testing::Environment {
  public:
	void SetUp() override {

	}

	void TearDown() override {
		FIDESlib::CKKS::DeregisterAllContexts();
	}
};

int main(int argc, char** argv) {
	::testing::InitGoogleTest(&argc, argv);
	::testing::AddGlobalTestEnvironment(new GlobalEnv());
	return RUN_ALL_TESTS();
}
