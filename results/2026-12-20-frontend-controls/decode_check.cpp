#define STB_IMAGE_IMPLEMENTATION
#include "/home/pulak/Desktop/issue7-llama-source/vendor/stb/stb_image.h"
#include <cstdio>
#include <iterator>
#include <vector>
#include <iostream>

int main() {
    const std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(std::cin), {}};
    int width, height, channels;
    unsigned char * rgb = stbi_load_from_memory(bytes.data(), int(bytes.size()), &width, &height, &channels, 3);
    if (!rgb) return 1;
    if (std::fwrite(&width, sizeof(width), 1, stdout) != 1 ||
        std::fwrite(&height, sizeof(height), 1, stdout) != 1 ||
        std::fwrite(rgb, 3, size_t(width) * height, stdout) != size_t(width) * height) return 2;
    stbi_image_free(rgb);
    return 0;
}
