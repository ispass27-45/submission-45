#include <fideslib.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace fideslib;

Ciphertext<DCRTPoly>
fheGaussianBlur(CryptoContext<DCRTPoly>& cc, const Ciphertext<DCRTPoly>& ctTile, int tileWidth,
				const std::vector<double>& kernel1d, const std::vector<int32_t>& hRotIndices, const std::vector<int32_t>& vRotIndices) {

	int kernelSize = static_cast<int>(kernel1d.size());
	int halfKernel = kernelSize / 2;
	uint32_t m	   = cc->GetCyclotomicOrder();

	auto precompH	= cc->EvalFastRotationPrecompute(ctTile);
	auto hRotations = cc->EvalFastRotation(ctTile, hRotIndices, m, precompH);

	auto ctHorizontal = cc->EvalMult(ctTile, kernel1d[halfKernel]);

	for (int k = 1; k <= halfKernel; ++k) {
		int leftIdx	 = (k - 1) * 2;
		int rightIdx = (k - 1) * 2 + 1;

		auto ctSum		= cc->EvalAdd(hRotations[leftIdx], hRotations[rightIdx]);
		auto ctWeighted = cc->EvalMult(ctSum, kernel1d[halfKernel - k]);
		ctHorizontal	= cc->EvalAdd(ctHorizontal, ctWeighted);
	}

	auto precompV	= cc->EvalFastRotationPrecompute(ctHorizontal);
	auto vRotations = cc->EvalFastRotation(ctHorizontal, vRotIndices, m, precompV);

	auto ctVertical = cc->EvalMult(ctHorizontal, kernel1d[halfKernel]);

	for (int k = 1; k <= halfKernel; ++k) {
		int upIdx	= (k - 1) * 2;
		int downIdx = (k - 1) * 2 + 1;

		auto ctSum		= cc->EvalAdd(vRotations[upIdx], vRotations[downIdx]);
		auto ctWeighted = cc->EvalMult(ctSum, kernel1d[halfKernel - k]);
		ctVertical		= cc->EvalAdd(ctVertical, ctWeighted);
	}

	return ctVertical;
}

void generateRotationIndices(int kernelSize, int tileWidth,
							 std::vector<int32_t>& hRotIndices,
							 std::vector<int32_t>& vRotIndices) {
	int halfKernel = kernelSize / 2;

	hRotIndices.clear();
	for (int k = 1; k <= halfKernel; ++k) {
		hRotIndices.push_back(k);
		hRotIndices.push_back(-k);
	}

	vRotIndices.clear();
	for (int k = 1; k <= halfKernel; ++k) {
		vRotIndices.push_back(k * tileWidth);
		vRotIndices.push_back(-k * tileWidth);
	}
}

std::vector<double> computeGaussianKernel1D(double sigma, int size) {
	std::vector<double> kernel(size);
	int halfSize = size / 2;
	double sum	 = 0.0;

	for (int i = 0; i < size; ++i) {
		int x	  = i - halfSize;
		kernel[i] = std::exp(-(x * x) / (2.0 * sigma * sigma));
		sum += kernel[i];
	}

	for (int i = 0; i < size; ++i) {
		kernel[i] /= sum;
	}

	return kernel;
}

struct Image {
	std::vector<uint8_t> data;
	int width;
	int height;
	int channels;
};

Image loadImage(const std::string& filename) {
	Image img;
	int w, h, c;
	uint8_t* data = stbi_load(filename.c_str(), &w, &h, &c, 1);
	if (!data) {
		std::cerr << "Failed to load image: " << filename << std::endl;
		exit(1);
	}
	img.width	 = w;
	img.height	 = h;
	img.channels = 1;
	img.data.assign(data, data + w * h);
	stbi_image_free(data);
	return img;
}

void saveImage(const std::string& filename, const Image& img) {
	stbi_write_png(filename.c_str(), img.width, img.height, img.channels, img.data.data(), img.width * img.channels);
}

std::vector<double> extractTile(const Image& img, int tileX, int tileY, int tileWidth, int tileHeight, int border) {
	int totalWidth	= tileWidth + 2 * border;
	int totalHeight = tileHeight + 2 * border;
	std::vector<double> tile(totalWidth * totalHeight);

	int startX = tileX * tileWidth - border;
	int startY = tileY * tileHeight - border;

	for (int y = 0; y < totalHeight; ++y) {
		for (int x = 0; x < totalWidth; ++x) {
			int imgX = startX + x;
			int imgY = startY + y;

			imgX = std::max(0, std::min(imgX, img.width - 1));
			imgY = std::max(0, std::min(imgY, img.height - 1));

			tile[y * totalWidth + x] = static_cast<double>(img.data[imgY * img.width + imgX]) / 255.0;
		}
	}

	return tile;
}

void insertTile(Image& img, const std::vector<double>& tile, int tileX, int tileY, int tileWidth, int tileHeight, int border) {
	int totalWidth = tileWidth + 2 * border;

	int startX = tileX * tileWidth;
	int startY = tileY * tileHeight;

	for (int y = 0; y < tileHeight; ++y) {
		for (int x = 0; x < tileWidth; ++x) {
			int imgX = startX + x;
			int imgY = startY + y;

			if (imgX < img.width && imgY < img.height) {
				int tileIdx						  = (y + border) * totalWidth + (x + border);
				double val						  = tile[tileIdx];
				val								  = std::max(0.0, std::min(1.0, val));
				img.data[imgY * img.width + imgX] = static_cast<uint8_t>(val * 255.0);
			}
		}
	}
}

std::vector<double> applyHorizontalConv(const std::vector<double>& tile, int width, int height, const std::vector<double>& kernel) {
	int kernelSize = static_cast<int>(kernel.size());
	int halfKernel = kernelSize / 2;
	std::vector<double> result(width * height);

	for (int y = 0; y < height; ++y) {
		for (int x = 0; x < width; ++x) {
			double sum = 0.0;
			for (int k = 0; k < kernelSize; ++k) {
				int srcX = std::max(0, std::min(x + k - halfKernel, width - 1));
				sum += tile[y * width + srcX] * kernel[k];
			}
			result[y * width + x] = sum;
		}
	}

	return result;
}

std::vector<double> applyVerticalConv(const std::vector<double>& tile, int width, int height, const std::vector<double>& kernel) {
	int kernelSize = static_cast<int>(kernel.size());
	int halfKernel = kernelSize / 2;
	std::vector<double> result(width * height);

	for (int y = 0; y < height; ++y) {
		for (int x = 0; x < width; ++x) {
			double sum = 0.0;
			for (int k = 0; k < kernelSize; ++k) {
				int srcY = std::max(0, std::min(y + k - halfKernel, height - 1));
				sum += tile[srcY * width + x] * kernel[k];
			}
			result[y * width + x] = sum;
		}
	}

	return result;
}

int main(int argc, char* argv[]) {
	std::cout << "FHE Gaussian Blur Filter" << std::endl;

	std::string inputFile  = "input.png";
	std::string outputFile = "output.png";
	double sigma		   = 10.0;
	int kernelSize		   = 21;
	int tileSize		   = 64;

	if (argc >= 2)
		inputFile = argv[1];
	if (argc >= 3)
		outputFile = argv[2];
	if (argc >= 4)
		sigma = std::stod(argv[3]);

	std::cout << "Input:  " << inputFile << std::endl;
	std::cout << "Output: " << outputFile << std::endl;
	std::cout << "Sigma:  " << sigma << std::endl;
	std::cout << "Kernel: " << kernelSize << "x" << kernelSize << std::endl;

	auto kernel1d = computeGaussianKernel1D(sigma, kernelSize);
	std::cout << "1D Kernel: ";
	for (const auto& k : kernel1d)
		std::cout << std::fixed << std::setprecision(4) << k << " ";
	std::cout << std::endl;

	Image img = loadImage(inputFile);
	std::cout << "Image size: " << img.width << "x" << img.height << std::endl;

	Image outputImg;
	outputImg.width	   = img.width;
	outputImg.height   = img.height;
	outputImg.channels = 1;
	outputImg.data.resize(img.width * img.height);

	int border		   = kernelSize / 2;
	int tileWithBorder = tileSize + 2 * border;
	tileWithBorder	   = 1 << static_cast<int>(std::floor(std::log2(tileWithBorder)));
	tileSize		   = tileWithBorder - 2 * border;
	int tilesX		   = (img.width + tileSize - 1) / tileSize;
	int tilesY		   = (img.height + tileSize - 1) / tileSize;
	int totalTiles	   = tilesX * tilesY;
	int tilePixels	   = tileWithBorder * tileWithBorder;

	std::cout << "Tiles: " << tilesX << "x" << tilesY << " = " << totalTiles << std::endl;
	std::cout << "Tile size with border: " << tileWithBorder << "x" << tileWithBorder << std::endl;
	std::cout << "Pixels per tile: " << tilePixels << std::endl;

	uint32_t batchSize			 = tilePixels;
	uint32_t multDepth			 = 4;
	uint32_t ring_dim			 = 1 << 14;
	ScalingTechnique rescaleTech = FLEXIBLEAUTO;

	uint32_t dcrtBits = 59;
	uint32_t firstMod = 60;
	uint32_t dnum	  = 3;

	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecurityLevel(SecurityLevel::HEStd_NotSet);
	parameters.SetRingDim(ring_dim);
	parameters.SetMultiplicativeDepth(multDepth);
	parameters.SetScalingModSize(dcrtBits);
	parameters.SetScalingTechnique(rescaleTech);
	parameters.SetFirstModSize(firstMod);
	parameters.SetKeySwitchTechnique(HYBRID);
	parameters.SetNumLargeDigits(dnum);
	parameters.SetBatchSize(batchSize);
	parameters.SetDevices({ 0 });
	parameters.SetPlaintextAutoload(false);
	parameters.SetCiphertextAutoload(true);

	CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

	cc->Enable(PKE);
	cc->Enable(KEYSWITCH);
	cc->Enable(LEVELEDSHE);
	cc->Enable(ADVANCEDSHE);
	cc->Enable(FHE);

	std::cout << "Ring dimension: " << cc->GetRingDimension() << std::endl;

	auto keys = cc->KeyGen();
	cc->EvalMultKeyGen(keys.secretKey);

	std::vector<int32_t> rotIndices;
	for (int k = 1; k <= kernelSize / 2; ++k) {
		rotIndices.push_back(k);
		rotIndices.push_back(-k);
		rotIndices.push_back(k * tileWithBorder);
		rotIndices.push_back(-k * tileWithBorder);
	}
	cc->EvalRotateKeyGen(keys.secretKey, rotIndices);

	cc->LoadContext(keys.publicKey);

	std::vector<int32_t> hRotIndices;
	std::vector<int32_t> vRotIndices;
	generateRotationIndices(kernelSize, tileWithBorder, hRotIndices, vRotIndices);

	std::cout << "Encrypting " << totalTiles << " tiles..." << std::endl;

	std::vector<std::vector<double>> tiles(totalTiles);
	std::vector<Ciphertext<DCRTPoly>> encryptedTiles(totalTiles);

	for (int ty = 0; ty < tilesY; ++ty) {
		for (int tx = 0; tx < tilesX; ++tx) {
			int idx	   = ty * tilesX + tx;
			tiles[idx] = extractTile(img, tx, ty, tileSize, tileSize, border);
			Plaintext ptxt = cc->MakeCKKSPackedPlaintext(tiles[idx]);
			encryptedTiles[idx] = cc->Encrypt(keys.publicKey, ptxt);
		}
	}
	cc->Synchronize();
	std::cout << "Encryption complete." << std::endl;

	std::cout << "Processing " << totalTiles << " tiles..." << std::endl;

	std::vector<Ciphertext<DCRTPoly>> blurredCiphertexts(totalTiles);

	auto startTime = std::chrono::high_resolution_clock::now();

	for (int ty = 0; ty < tilesY; ++ty) {
		for (int tx = 0; tx < tilesX; ++tx) {
			int idx					= ty * tilesX + tx;
			blurredCiphertexts[idx] = fheGaussianBlur(cc, encryptedTiles[idx], tileWithBorder, kernel1d, hRotIndices, vRotIndices);
		}
	}

	cc->Synchronize();
	auto endTime						= std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> totalTime = endTime - startTime;

	std::cout << "FHE computation time: " << std::fixed << std::setprecision(2) << totalTime.count() << " s" << std::endl;

	std::cout << "Decrypting results..." << std::endl;

	for (int ty = 0; ty < tilesY; ++ty) {
		for (int tx = 0; tx < tilesX; ++tx) {
			int idx = ty * tilesX + tx;
			Plaintext ptxtResult;
			cc->Decrypt(keys.secretKey, blurredCiphertexts[idx], &ptxtResult);
			ptxtResult->SetLength(tiles[idx].size());
			auto blurredTile = ptxtResult->GetRealPackedValue();
			insertTile(outputImg, blurredTile, tx, ty, tileSize, tileSize, border);
		}
	}

	saveImage(outputFile, outputImg);
	std::cout << "Output saved to: " << outputFile << std::endl;

	return 0;
}
