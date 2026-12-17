//
// NVVideoVP9Entropy.cpp
// NVGeForce
//
// Copyright © 2026 lzhoang2801. All rights reserved.
//

#include "NVGeForce/NVVideoVP9Decode.hpp"

static constexpr uint8_t kf_partition_probs[16][3] {{158, 97, 94},
                                                    {93, 24, 99},
                                                    {85, 119, 44},
                                                    {62, 59, 67},
                                                    {149, 53, 53},
                                                    {94, 20, 48},
                                                    {83, 53, 24},
                                                    {52, 18, 18},
                                                    {150, 40, 39},
                                                    {78, 12, 26},
                                                    {67, 33, 11},
                                                    {24, 7, 5},
                                                    {174, 35, 49},
                                                    {68, 11, 27},
                                                    {57, 15, 9},
                                                    {12, 3, 3}};
static constexpr uint8_t kf_y_mode_probs[10][10][9] {{{137, 30, 42, 148, 151, 207, 70, 52, 91},
                                                      {92, 45, 102, 136, 116, 180, 74, 90, 100},
                                                      {73, 32, 19, 187, 222, 215, 46, 34, 100},
                                                      {91, 30, 32, 116, 121, 186, 93, 86, 94},
                                                      {72, 35, 36, 149, 68, 206, 68, 63, 105},
                                                      {73, 31, 28, 138, 57, 124, 55, 122, 151},
                                                      {67, 23, 21, 140, 126, 197, 40, 37, 171},
                                                      {86, 27, 28, 128, 154, 212, 45, 43, 53},
                                                      {74, 32, 27, 107, 86, 160, 63, 134, 102},
                                                      {59, 67, 44, 140, 161, 202, 78, 67, 119}},
                                                     {{63, 36, 126, 146, 123, 158, 60, 90, 96},
                                                      {43, 46, 168, 134, 107, 128, 69, 142, 92},
                                                      {44, 29, 68, 159, 201, 177, 50, 57, 77},
                                                      {58, 38, 76, 114, 97, 172, 78, 133, 92},
                                                      {46, 41, 76, 140, 63, 184, 69, 112, 57},
                                                      {38, 32, 85, 140, 46, 112, 54, 151, 133},
                                                      {39, 27, 61, 131, 110, 175, 44, 75, 136},
                                                      {52, 30, 74, 113, 130, 175, 51, 64, 58},
                                                      {47, 35, 80, 100, 74, 143, 64, 163, 74},
                                                      {36, 61, 116, 114, 128, 162, 80, 125, 82}},
                                                     {{82, 26, 26, 171, 208, 204, 44, 32, 105},
                                                      {55, 44, 68, 166, 179, 192, 57, 57, 108},
                                                      {42, 26, 11, 199, 241, 228, 23, 15, 85},
                                                      {68, 42, 19, 131, 160, 199, 55, 52, 83},
                                                      {58, 50, 25, 139, 115, 232, 39, 52, 118},
                                                      {50, 35, 33, 153, 104, 162, 64, 59, 131},
                                                      {44, 24, 16, 150, 177, 202, 33, 19, 156},
                                                      {55, 27, 12, 153, 203, 218, 26, 27, 49},
                                                      {53, 49, 21, 110, 116, 168, 59, 80, 76},
                                                      {38, 72, 19, 168, 203, 212, 50, 50, 107}},
                                                     {{103, 26, 36, 129, 132, 201, 83, 80, 93},
                                                      {59, 38, 83, 112, 103, 162, 98, 136, 90},
                                                      {62, 30, 23, 158, 200, 207, 59, 57, 50},
                                                      {67, 30, 29, 84, 86, 191, 102, 91, 59},
                                                      {60, 32, 33, 112, 71, 220, 64, 89, 104},
                                                      {53, 26, 34, 130, 56, 149, 84, 120, 103},
                                                      {53, 21, 23, 133, 109, 210, 56, 77, 172},
                                                      {77, 19, 29, 112, 142, 228, 55, 66, 36},
                                                      {61, 29, 29, 93, 97, 165, 83, 175, 162},
                                                      {47, 47, 43, 114, 137, 181, 100, 99, 95}},
                                                     {{69, 23, 29, 128, 83, 199, 46, 44, 101},
                                                      {53, 40, 55, 139, 69, 183, 61, 80, 110},
                                                      {40, 29, 19, 161, 180, 207, 43, 24, 91},
                                                      {60, 34, 19, 105, 61, 198, 53, 64, 89},
                                                      {52, 31, 22, 158, 40, 209, 58, 62, 89},
                                                      {44, 31, 29, 147, 46, 158, 56, 102, 198},
                                                      {35, 19, 12, 135, 87, 209, 41, 45, 167},
                                                      {55, 25, 21, 118, 95, 215, 38, 39, 66},
                                                      {51, 38, 25, 113, 58, 164, 70, 93, 97},
                                                      {47, 54, 34, 146, 108, 203, 72, 103, 151}},
                                                     {{64, 19, 37, 156, 66, 138, 49, 95, 133},
                                                      {46, 27, 80, 150, 55, 124, 55, 121, 135},
                                                      {36, 23, 27, 165, 149, 166, 54, 64, 118},
                                                      {53, 21, 36, 131, 63, 163, 60, 109, 81},
                                                      {40, 26, 35, 154, 40, 185, 51, 97, 123},
                                                      {35, 19, 34, 179, 19, 97, 48, 129, 124},
                                                      {36, 20, 26, 136, 62, 164, 33, 77, 154},
                                                      {45, 18, 32, 130, 90, 157, 40, 79, 91},
                                                      {45, 26, 28, 129, 45, 129, 49, 147, 123},
                                                      {38, 44, 51, 136, 74, 162, 57, 97, 121}},
                                                     {{75, 17, 22, 136, 138, 185, 32, 34, 166},
                                                      {56, 39, 58, 133, 117, 173, 48, 53, 187},
                                                      {35, 21, 12, 161, 212, 207, 20, 23, 145},
                                                      {56, 29, 19, 117, 109, 181, 55, 68, 112},
                                                      {47, 29, 17, 153, 64, 220, 59, 51, 114},
                                                      {46, 16, 24, 136, 76, 147, 41, 64, 172},
                                                      {34, 17, 11, 108, 152, 187, 13, 15, 209},
                                                      {51, 24, 14, 115, 133, 209, 32, 26, 104},
                                                      {55, 30, 18, 122, 79, 179, 44, 88, 116},
                                                      {37, 49, 25, 129, 168, 164, 41, 54, 148}},
                                                     {{82, 22, 32, 127, 143, 213, 39, 41, 70},
                                                      {62, 44, 61, 123, 105, 189, 48, 57, 64},
                                                      {47, 25, 17, 175, 222, 220, 24, 30, 86},
                                                      {68, 36, 17, 106, 102, 206, 59, 74, 74},
                                                      {57, 39, 23, 151, 68, 216, 55, 63, 58},
                                                      {49, 30, 35, 141, 70, 168, 82, 40, 115},
                                                      {51, 25, 15, 136, 129, 202, 38, 35, 139},
                                                      {68, 26, 16, 111, 141, 215, 29, 28, 28},
                                                      {59, 39, 19, 114, 75, 180, 77, 104, 42},
                                                      {40, 61, 26, 126, 152, 206, 61, 59, 93}},
                                                     {{78, 23, 39, 111, 117, 170, 74, 124, 94},
                                                      {48, 34, 86, 101, 92, 146, 78, 179, 134},
                                                      {47, 22, 24, 138, 187, 178, 68, 69, 59},
                                                      {56, 25, 33, 105, 112, 187, 95, 177, 129},
                                                      {48, 31, 27, 114, 63, 183, 82, 116, 56},
                                                      {43, 28, 37, 121, 63, 123, 61, 192, 169},
                                                      {42, 17, 24, 109, 97, 177, 56, 76, 122},
                                                      {58, 18, 28, 105, 139, 182, 70, 92, 63},
                                                      {46, 23, 32, 74, 86, 150, 67, 183, 88},
                                                      {36, 38, 48, 92, 122, 165, 88, 137, 91}},
                                                     {{65, 70, 60, 155, 159, 199, 61, 60, 81},
                                                      {44, 78, 115, 132, 119, 173, 71, 112, 93},
                                                      {39, 38, 21, 184, 227, 206, 42, 32, 64},
                                                      {58, 47, 36, 124, 137, 193, 80, 82, 78},
                                                      {49, 50, 35, 144, 95, 205, 63, 78, 59},
                                                      {41, 53, 52, 148, 71, 142, 65, 128, 51},
                                                      {40, 36, 28, 143, 143, 202, 40, 55, 137},
                                                      {52, 34, 29, 129, 183, 227, 42, 35, 43},
                                                      {42, 44, 44, 104, 105, 164, 64, 130, 80},
                                                      {43, 81, 53, 140, 169, 204, 68, 84, 72}}};
static constexpr uint8_t kf_uv_mode_probs[10][9] {{144, 11, 54, 157, 195, 130, 46, 58, 108},
                                                  {118, 15, 123, 148, 131, 101, 44, 93, 131},
                                                  {113, 12, 23, 188, 226, 142, 26, 32, 125},
                                                  {120, 11, 50, 123, 163, 135, 64, 77, 103},
                                                  {113, 9, 36, 155, 111, 157, 32, 44, 161},
                                                  {116, 9, 55, 176, 76, 96, 37, 61, 149},
                                                  {115, 9, 28, 141, 161, 167, 21, 25, 193},
                                                  {120, 12, 32, 145, 195, 142, 32, 38, 86},
                                                  {116, 12, 64, 120, 140, 125, 49, 115, 121},
                                                  {102, 19, 66, 162, 182, 122, 35, 59, 128}};
static constexpr uint8_t default_partition_probs[16][3] {{199, 122, 141},
                                                         {147, 63, 159},
                                                         {148, 133, 118},
                                                         {121, 104, 114},
                                                         {174, 73, 87},
                                                         {92, 41, 83},
                                                         {82, 99, 50},
                                                         {53, 39, 39},
                                                         {177, 58, 59},
                                                         {68, 26, 63},
                                                         {52, 79, 25},
                                                         {17, 14, 12},
                                                         {222, 34, 30},
                                                         {72, 16, 44},
                                                         {58, 32, 12},
                                                         {10, 7, 6}};
static constexpr uint8_t default_y_mode_probs[4][9] {{65, 32, 18, 144, 162, 194, 41, 51, 98},
                                                     {132, 68, 18, 165, 217, 196, 45, 40, 78},
                                                     {173, 80, 19, 176, 240, 193, 64, 35, 46},
                                                     {221, 135, 38, 194, 248, 121, 96, 85, 29}};
static constexpr uint8_t default_uv_mode_probs[10][9] {{120, 7, 76, 176, 208, 126, 28, 54, 103},
                                                       {48, 12, 154, 155, 139, 90, 34, 117, 119},
                                                       {67, 6, 25, 204, 243, 158, 13, 21, 96},
                                                       {97, 5, 44, 131, 176, 139, 48, 68, 97},
                                                       {83, 5, 42, 156, 111, 152, 26, 49, 152},
                                                       {80, 5, 58, 178, 74, 83, 33, 62, 145},
                                                       {86, 5, 32, 154, 192, 168, 14, 22, 163},
                                                       {85, 5, 32, 156, 216, 148, 19, 29, 73},
                                                       {77, 7, 64, 116, 132, 122, 37, 126, 120},
                                                       {101, 21, 107, 181, 192, 103, 19, 67, 125}};
static constexpr uint8_t default_skip_prob[3] {192, 128, 64};
static constexpr uint8_t default_is_inter_prob[4] {9, 102, 187, 225};
static constexpr uint8_t default_comp_mode_prob[5] {239, 183, 119, 96, 41};
static constexpr uint8_t default_comp_ref_prob[5] {50, 126, 123, 221, 226};
static constexpr uint8_t default_single_ref_prob[5][2] {{33, 16}, {77, 74}, {142, 142}, {172, 170}, {238, 247}};
static constexpr uint8_t default_mv_sign_prob[2] {128, 128};
static constexpr uint8_t default_mv_bits_prob[2][10] {{136, 140, 148, 160, 176, 192, 224, 234, 234, 240},
                                                      {136, 140, 148, 160, 176, 192, 224, 234, 234, 240}};
static constexpr uint8_t default_mv_class0_bit_prob[2] {216, 208};
static constexpr uint8_t default_tx_probs[4][2][3] {
    {{0, 0, 0}, {0, 0, 0}}, {{100, 0, 0}, {66, 0, 0}}, {{20, 152, 0}, {15, 101, 0}}, {{3, 136, 37}, {5, 52, 13}}};
static constexpr uint8_t default_inter_mode_probs[7][3] {
    {2, 173, 34}, {7, 145, 85}, {7, 166, 63}, {7, 94, 66}, {8, 64, 46}, {17, 81, 31}, {25, 29, 30}};
static constexpr uint8_t default_interp_filter_probs[4][2] {{235, 162}, {36, 255}, {34, 3}, {149, 144}};
static constexpr uint8_t default_mv_joint_probs[3] {32, 64, 96};
static constexpr uint8_t default_mv_class_probs[2][10] {{224, 144, 192, 168, 192, 176, 192, 198, 198, 245},
                                                        {216, 128, 176, 160, 176, 176, 192, 198, 198, 208}};
static constexpr uint8_t default_mv_class0_fr_probs[2][2][3] {{{128, 128, 64}, {96, 112, 64}},
                                                              {{128, 128, 64}, {96, 112, 64}}};
static constexpr uint8_t default_mv_class0_hp_prob[2] {160, 160};
static constexpr uint8_t default_mv_fr_probs[2][3] {{64, 96, 64}, {64, 96, 64}};
static constexpr uint8_t default_mv_hp_prob[2] {128, 128};
static constexpr uint8_t default_coef_probs[4][2][2][6][6][3] {
    {{{{{195, 29, 183}, {84, 49, 136}, {8, 42, 71}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{31, 107, 169}, {35, 99, 159}, {17, 82, 140}, {8, 66, 114}, {2, 44, 76}, {1, 19, 32}},
       {{40, 132, 201}, {29, 114, 187}, {13, 91, 157}, {7, 75, 127}, {3, 58, 95}, {1, 28, 47}},
       {{69, 142, 221}, {42, 122, 201}, {15, 91, 159}, {6, 67, 121}, {1, 42, 77}, {1, 17, 31}},
       {{102, 148, 228}, {67, 117, 204}, {17, 82, 154}, {6, 59, 114}, {2, 39, 75}, {1, 15, 29}},
       {{156, 57, 233}, {119, 57, 212}, {58, 48, 163}, {29, 40, 124}, {12, 30, 81}, {3, 12, 31}}},
      {{{191, 107, 226}, {124, 117, 204}, {25, 99, 155}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{29, 148, 210}, {37, 126, 194}, {8, 93, 157}, {2, 68, 118}, {1, 39, 69}, {1, 17, 33}},
       {{41, 151, 213}, {27, 123, 193}, {3, 82, 144}, {1, 58, 105}, {1, 32, 60}, {1, 13, 26}},
       {{59, 159, 220}, {23, 126, 198}, {4, 88, 151}, {1, 66, 114}, {1, 38, 71}, {1, 18, 34}},
       {{114, 136, 232}, {51, 114, 207}, {11, 83, 155}, {3, 56, 105}, {1, 33, 65}, {1, 17, 34}},
       {{149, 65, 234}, {121, 57, 215}, {61, 49, 166}, {28, 36, 114}, {12, 25, 76}, {3, 16, 42}}}},
     {{{{214, 49, 220}, {132, 63, 188}, {42, 65, 137}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{85, 137, 221}, {104, 131, 216}, {49, 111, 192}, {21, 87, 155}, {2, 49, 87}, {1, 16, 28}},
       {{89, 163, 230}, {90, 137, 220}, {29, 100, 183}, {10, 70, 135}, {2, 42, 81}, {1, 17, 33}},
       {{108, 167, 237}, {55, 133, 222}, {15, 97, 179}, {4, 72, 135}, {1, 45, 85}, {1, 19, 38}},
       {{124, 146, 240}, {66, 124, 224}, {17, 88, 175}, {4, 58, 122}, {1, 36, 75}, {1, 18, 37}},
       {{141, 79, 241}, {126, 70, 227}, {66, 58, 182}, {30, 44, 136}, {12, 34, 96}, {2, 20, 47}}},
      {{{229, 99, 249}, {143, 111, 235}, {46, 109, 192}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{82, 158, 236}, {94, 146, 224}, {25, 117, 191}, {9, 87, 149}, {3, 56, 99}, {1, 33, 57}},
       {{83, 167, 237}, {68, 145, 222}, {10, 103, 177}, {2, 72, 131}, {1, 41, 79}, {1, 20, 39}},
       {{99, 167, 239}, {47, 141, 224}, {10, 104, 178}, {2, 73, 133}, {1, 44, 85}, {1, 22, 47}},
       {{127, 145, 243}, {71, 129, 228}, {17, 93, 177}, {3, 61, 124}, {1, 41, 84}, {1, 21, 52}},
       {{157, 78, 244}, {140, 72, 231}, {69, 58, 184}, {31, 44, 137}, {14, 38, 105}, {8, 23, 61}}}}},
    {{{{{125, 34, 187}, {52, 41, 133}, {6, 31, 56}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{37, 109, 153}, {51, 102, 147}, {23, 87, 128}, {8, 67, 101}, {1, 41, 63}, {1, 19, 29}},
       {{31, 154, 185}, {17, 127, 175}, {6, 96, 145}, {2, 73, 114}, {1, 51, 82}, {1, 28, 45}},
       {{23, 163, 200}, {10, 131, 185}, {2, 93, 148}, {1, 67, 111}, {1, 41, 69}, {1, 14, 24}},
       {{29, 176, 217}, {12, 145, 201}, {3, 101, 156}, {1, 69, 111}, {1, 39, 63}, {1, 14, 23}},
       {{57, 192, 233}, {25, 154, 215}, {6, 109, 167}, {3, 78, 118}, {1, 48, 69}, {1, 21, 29}}},
      {{{202, 105, 245}, {108, 106, 216}, {18, 90, 144}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{33, 172, 219}, {64, 149, 206}, {14, 117, 177}, {5, 90, 141}, {2, 61, 95}, {1, 37, 57}},
       {{33, 179, 220}, {11, 140, 198}, {1, 89, 148}, {1, 60, 104}, {1, 33, 57}, {1, 12, 21}},
       {{30, 181, 221}, {8, 141, 198}, {1, 87, 145}, {1, 58, 100}, {1, 31, 55}, {1, 12, 20}},
       {{32, 186, 224}, {7, 142, 198}, {1, 86, 143}, {1, 58, 100}, {1, 31, 55}, {1, 12, 22}},
       {{57, 192, 227}, {20, 143, 204}, {3, 96, 154}, {1, 68, 112}, {1, 42, 69}, {1, 19, 32}}}},
     {{{{212, 35, 215}, {113, 47, 169}, {29, 48, 105}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{74, 129, 203}, {106, 120, 203}, {49, 107, 178}, {19, 84, 144}, {4, 50, 84}, {1, 15, 25}},
       {{71, 172, 217}, {44, 141, 209}, {15, 102, 173}, {6, 76, 133}, {2, 51, 89}, {1, 24, 42}},
       {{64, 185, 231}, {31, 148, 216}, {8, 103, 175}, {3, 74, 131}, {1, 46, 81}, {1, 18, 30}},
       {{65, 196, 235}, {25, 157, 221}, {5, 105, 174}, {1, 67, 120}, {1, 38, 69}, {1, 15, 30}},
       {{65, 204, 238}, {30, 156, 224}, {7, 107, 177}, {2, 70, 124}, {1, 42, 73}, {1, 18, 34}}},
      {{{225, 86, 251}, {144, 104, 235}, {42, 99, 181}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{85, 175, 239}, {112, 165, 229}, {29, 136, 200}, {12, 103, 162}, {6, 77, 123}, {2, 53, 84}},
       {{75, 183, 239}, {30, 155, 221}, {3, 106, 171}, {1, 74, 128}, {1, 44, 76}, {1, 17, 28}},
       {{73, 185, 240}, {27, 159, 222}, {2, 107, 172}, {1, 75, 127}, {1, 42, 73}, {1, 17, 29}},
       {{62, 190, 238}, {21, 159, 222}, {2, 107, 172}, {1, 72, 122}, {1, 40, 71}, {1, 18, 32}},
       {{61, 199, 240}, {27, 161, 226}, {4, 113, 180}, {1, 76, 129}, {1, 46, 80}, {1, 23, 41}}}}},
    {{{{{7, 27, 153}, {5, 30, 95}, {1, 16, 30}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{50, 75, 127}, {57, 75, 124}, {27, 67, 108}, {10, 54, 86}, {1, 33, 52}, {1, 12, 18}},
       {{43, 125, 151}, {26, 108, 148}, {7, 83, 122}, {2, 59, 89}, {1, 38, 60}, {1, 17, 27}},
       {{23, 144, 163}, {13, 112, 154}, {2, 75, 117}, {1, 50, 81}, {1, 31, 51}, {1, 14, 23}},
       {{18, 162, 185}, {6, 123, 171}, {1, 78, 125}, {1, 51, 86}, {1, 31, 54}, {1, 14, 23}},
       {{15, 199, 227}, {3, 150, 204}, {1, 91, 146}, {1, 55, 95}, {1, 30, 53}, {1, 11, 20}}},
      {{{19, 55, 240}, {19, 59, 196}, {3, 52, 105}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{41, 166, 207}, {104, 153, 199}, {31, 123, 181}, {14, 101, 152}, {5, 72, 106}, {1, 36, 52}},
       {{35, 176, 211}, {12, 131, 190}, {2, 88, 144}, {1, 60, 101}, {1, 36, 60}, {1, 16, 28}},
       {{28, 183, 213}, {8, 134, 191}, {1, 86, 142}, {1, 56, 96}, {1, 30, 53}, {1, 12, 20}},
       {{20, 190, 215}, {4, 135, 192}, {1, 84, 139}, {1, 53, 91}, {1, 28, 49}, {1, 11, 20}},
       {{13, 196, 216}, {2, 137, 192}, {1, 86, 143}, {1, 57, 99}, {1, 32, 56}, {1, 13, 24}}}},
     {{{{211, 29, 217}, {96, 47, 156}, {22, 43, 87}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{78, 120, 193}, {111, 116, 186}, {46, 102, 164}, {15, 80, 128}, {2, 49, 76}, {1, 18, 28}},
       {{71, 161, 203}, {42, 132, 192}, {10, 98, 150}, {3, 69, 109}, {1, 44, 70}, {1, 18, 29}},
       {{57, 186, 211}, {30, 140, 196}, {4, 93, 146}, {1, 62, 102}, {1, 38, 65}, {1, 16, 27}},
       {{47, 199, 217}, {14, 145, 196}, {1, 88, 142}, {1, 57, 98}, {1, 36, 62}, {1, 15, 26}},
       {{26, 219, 229}, {5, 155, 207}, {1, 94, 151}, {1, 60, 104}, {1, 36, 62}, {1, 16, 28}}},
      {{{233, 29, 248}, {146, 47, 220}, {43, 52, 140}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{100, 163, 232}, {179, 161, 222}, {63, 142, 204}, {37, 113, 174}, {26, 89, 137}, {18, 68, 97}},
       {{85, 181, 230}, {32, 146, 209}, {7, 100, 164}, {3, 71, 121}, {1, 45, 77}, {1, 18, 30}},
       {{65, 187, 230}, {20, 148, 207}, {2, 97, 159}, {1, 68, 116}, {1, 40, 70}, {1, 14, 29}},
       {{40, 194, 227}, {8, 147, 204}, {1, 94, 155}, {1, 65, 112}, {1, 39, 66}, {1, 14, 26}},
       {{16, 208, 228}, {3, 151, 207}, {1, 98, 160}, {1, 67, 117}, {1, 41, 74}, {1, 17, 31}}}}},
    {{{{{17, 38, 140}, {7, 34, 80}, {1, 17, 29}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{37, 75, 128}, {41, 76, 128}, {26, 66, 116}, {12, 52, 94}, {2, 32, 55}, {1, 10, 16}},
       {{50, 127, 154}, {37, 109, 152}, {16, 82, 121}, {5, 59, 85}, {1, 35, 54}, {1, 13, 20}},
       {{40, 142, 167}, {17, 110, 157}, {2, 71, 112}, {1, 44, 72}, {1, 27, 45}, {1, 11, 17}},
       {{30, 175, 188}, {9, 124, 169}, {1, 74, 116}, {1, 48, 78}, {1, 30, 49}, {1, 11, 18}},
       {{10, 222, 223}, {2, 150, 194}, {1, 83, 128}, {1, 48, 79}, {1, 27, 45}, {1, 11, 17}}},
      {{{36, 41, 235}, {29, 36, 193}, {10, 27, 111}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{85, 165, 222}, {177, 162, 215}, {110, 135, 195}, {57, 113, 168}, {23, 83, 120}, {10, 49, 61}},
       {{85, 190, 223}, {36, 139, 200}, {5, 90, 146}, {1, 60, 103}, {1, 38, 65}, {1, 18, 30}},
       {{72, 202, 223}, {23, 141, 199}, {2, 86, 140}, {1, 56, 97}, {1, 36, 61}, {1, 16, 27}},
       {{55, 218, 225}, {13, 145, 200}, {1, 86, 141}, {1, 57, 99}, {1, 35, 61}, {1, 13, 22}},
       {{15, 235, 212}, {1, 132, 184}, {1, 84, 139}, {1, 57, 97}, {1, 34, 56}, {1, 14, 23}}}},
     {{{{181, 21, 201}, {61, 37, 123}, {10, 38, 71}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{47, 106, 172}, {95, 104, 173}, {42, 93, 159}, {18, 77, 131}, {4, 50, 81}, {1, 17, 23}},
       {{62, 147, 199}, {44, 130, 189}, {28, 102, 154}, {18, 75, 115}, {2, 44, 65}, {1, 12, 19}},
       {{55, 153, 210}, {24, 130, 194}, {3, 93, 146}, {1, 61, 97}, {1, 31, 50}, {1, 10, 16}},
       {{49, 186, 223}, {17, 148, 204}, {1, 96, 142}, {1, 53, 83}, {1, 26, 44}, {1, 11, 17}},
       {{13, 217, 212}, {2, 136, 180}, {1, 78, 124}, {1, 50, 83}, {1, 29, 49}, {1, 14, 23}}},
      {{{197, 13, 247}, {82, 17, 222}, {25, 17, 162}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
       {{126, 186, 247}, {234, 191, 243}, {176, 177, 234}, {104, 158, 220}, {66, 128, 186}, {55, 90, 137}},
       {{111, 197, 242}, {46, 158, 219}, {9, 104, 171}, {2, 65, 125}, {1, 44, 80}, {1, 17, 91}},
       {{104, 208, 245}, {39, 168, 224}, {3, 109, 162}, {1, 79, 124}, {1, 50, 102}, {1, 43, 102}},
       {{84, 220, 246}, {31, 177, 231}, {2, 115, 180}, {1, 79, 134}, {1, 55, 77}, {1, 60, 79}},
       {{43, 243, 240}, {8, 180, 217}, {1, 115, 166}, {1, 84, 121}, {1, 51, 67}, {1, 16, 6}}}}}};

void NVVP9Probs::setDefaults() {
    for (unsigned i = 0; i < 2; ++i) {
        tx8[i][0] = default_tx_probs[1][i][0];
        for (unsigned j = 0; j < 2; ++j)
            tx16[i][j] = default_tx_probs[2][i][j];
        for (unsigned j = 0; j < 3; ++j)
            tx32[i][j] = default_tx_probs[3][i][j];
    }
    memcpy(coef, default_coef_probs, sizeof(coef));
    memcpy(skip, default_skip_prob, sizeof(skip));
    memcpy(interMode, default_inter_mode_probs, sizeof(interMode));
    memcpy(interpFilter, default_interp_filter_probs, sizeof(interpFilter));
    memcpy(isInter, default_is_inter_prob, sizeof(isInter));
    memcpy(compMode, default_comp_mode_prob, sizeof(compMode));
    memcpy(singleRef, default_single_ref_prob, sizeof(singleRef));
    memcpy(compRef, default_comp_ref_prob, sizeof(compRef));
    memcpy(yMode, default_y_mode_probs, sizeof(yMode));
    memcpy(uvMode, default_uv_mode_probs, sizeof(uvMode));
    memcpy(partition, default_partition_probs, sizeof(partition));
    memcpy(mvJoint, default_mv_joint_probs, sizeof(mvJoint));
    memcpy(mvSign, default_mv_sign_prob, sizeof(mvSign));
    memcpy(mvClass, default_mv_class_probs, sizeof(mvClass));
    memcpy(mvClass0Bit, default_mv_class0_bit_prob, sizeof(mvClass0Bit));
    memcpy(mvBits, default_mv_bits_prob, sizeof(mvBits));
    memcpy(mvClass0Fr, default_mv_class0_fr_probs, sizeof(mvClass0Fr));
    memcpy(mvFr, default_mv_fr_probs, sizeof(mvFr));
    memcpy(mvClass0Hp, default_mv_class0_hp_prob, sizeof(mvClass0Hp));
    memcpy(mvHp, default_mv_hp_prob, sizeof(mvHp));
}

void nvVP9PackProbs(nvdec_vp9EntropyProbs_t &e, const NVVP9Probs &p, const NVVP9Frame &f) {
    memset(&e, 0, sizeof(e));
    for (unsigned i = 0; i < 10; ++i) {
        for (unsigned j = 0; j < 10; ++j) {
            memcpy(e.kf_bmode_prob[i][j], kf_y_mode_probs[i][j], 8);
            e.kf_bmode_probB[i][j][0] = kf_y_mode_probs[i][j][8];
        }
        memcpy(e.kf_uv_mode_prob[i], kf_uv_mode_probs[i], 8);
        e.kf_uv_mode_probB[i][0] = kf_uv_mode_probs[i][8];
    }
    if (f.segEnabled && f.segUpdateMap) {
        memcpy(e.mb_segment_tree_probs, f.segTreeProbs, 7);
        memcpy(e.segment_pred_probs, f.segPredProbs, 3);
    } else {
        memset(e.mb_segment_tree_probs, 255, 7);
        memset(e.segment_pred_probs, 255, 3);
    }
    nvdec_vp9AdaptiveEntropyProbs_t &a = e.a;
    for (unsigned i = 0; i < 7; ++i)
        memcpy(a.inter_mode_prob[i], p.interMode[i], 3);
    memcpy(a.intra_inter_prob, p.isInter, 4);
    for (unsigned i = 0; i < 10; ++i) {
        memcpy(a.uv_mode_prob[i], p.uvMode[i], 8);
        a.uv_mode_probB[i][0] = p.uvMode[i][8];
    }
    for (unsigned i = 0; i < 2; ++i) {
        a.tx8x8_prob[i][0] = p.tx8[i][0];
        memcpy(a.tx16x16_prob[i], p.tx16[i], 2);
        memcpy(a.tx32x32_prob[i], p.tx32[i], 3);
    }
    for (unsigned i = 0; i < 4; ++i) {
        memcpy(a.sb_ymode_prob[i], p.yMode[i], 8);
        a.sb_ymode_probB[i][0] = p.yMode[i][8];
    }
    for (unsigned i = 0; i < 16; ++i) {
        memcpy(a.partition_prob[0][i], kf_partition_probs[i], 3);
        memcpy(a.partition_prob[1][i], p.partition[i], 3);
    }
    memcpy(a.switchable_interp_prob, p.interpFilter, sizeof(a.switchable_interp_prob));
    memcpy(a.comp_inter_prob, p.compMode, 5);
    memcpy(a.mbskip_probs, p.skip, 3);
    nvdec_nmv_context &m = a.nmvc;
    memcpy(m.joints, p.mvJoint, 3);
    for (unsigned i = 0; i < 2; ++i) {
        m.sign[i] = p.mvSign[i];
        m.class0[i][0] = p.mvClass0Bit[i];
        memcpy(m.fp[i], p.mvFr[i], 3);
        m.class0_hp[i] = p.mvClass0Hp[i];
        m.hp[i] = p.mvHp[i];
        memcpy(m.classes[i], p.mvClass[i], 10);
        memcpy(m.class0_fp[i], p.mvClass0Fr[i], sizeof(m.class0_fp[i]));
        memcpy(m.bits[i], p.mvBits[i], 10);
    }
    memcpy(a.single_ref_prob, p.singleRef, sizeof(a.single_ref_prob));
    memcpy(a.comp_ref_prob, p.compRef, 5);
    unsigned char (*coef[4])[2][6][6][4] {a.probCoeffs, a.probCoeffs8x8, a.probCoeffs16x16, a.probCoeffs32x32};
    for (unsigned t = 0; t < 4; ++t)
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < 6; ++l)
                        memcpy(coef[t][i][j][k][l], p.coef[t][i][j][k][l], 3);
}

uint8_t nvVP9MergeProb(unsigned pre, uint64_t ct0, uint64_t ct1, uint64_t sat, uint64_t maxFactor) {
    const uint64_t den = ct0 + ct1;
    uint64_t prob = 128;
    if (den) {
        const uint64_t q = (ct0 * 256 + (den >> 1)) / den;
        prob = q < 1 ? 1 : q > 255 ? 255 : q;
    }
    const uint64_t count = den < sat ? den : sat;
    const uint64_t factor = maxFactor * count / sat;
    return static_cast<uint8_t>((pre * (256 - factor) + prob * factor + 128) >> 8);
}

static uint64_t nvVP9MergeProbs(
    const int8_t *tree, unsigned i, uint8_t *probs, const uint32_t *counts, uint64_t sat, uint64_t maxFactor) {
    const int sl = tree[i], sr = tree[i + 1];
    const uint64_t l =
        sl <= 0 ? counts[-sl] : nvVP9MergeProbs(tree, static_cast<unsigned>(sl), probs, counts, sat, maxFactor);
    const uint64_t r =
        sr <= 0 ? counts[-sr] : nvVP9MergeProbs(tree, static_cast<unsigned>(sr), probs, counts, sat, maxFactor);
    probs[i >> 1] = nvVP9MergeProb(probs[i >> 1], l, r, sat, maxFactor);
    return l + r;
}

void nvVP9AdaptTree(const int8_t *tree, uint8_t *probs, const uint32_t *counts) {
    nvVP9MergeProbs(tree, 0, probs, counts, 20, 128);
}

static uint8_t nvVP9AdaptBin(uint8_t p, const uint32_t c[2]) { return nvVP9MergeProb(p, c[0], c[1], 20, 128); }

static constexpr int8_t kNVVP9IntraModeTree[18] {-0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7};
static constexpr int8_t kNVVP9PartitionTree[6] {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9InterpTree[4] {-kNVVP9EightTap, 2, -kNVVP9Smooth, -kNVVP9Sharp};
static constexpr int8_t kNVVP9Tx32Tree[6] {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9Tx16Tree[4] {-0, 2, -1, -2};
static constexpr int8_t kNVVP9Tx8Tree[2] {-0, -1};
static constexpr int8_t kNVVP9InterModeTree[6] {-2, 2, -0, 4, -1, -3};
static constexpr int8_t kNVVP9MvJointTree[6] {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9MvClassTree[20] {-0, 2,  -1, 4,  6,  8,  -2, -3, 10, 12,
                                               -4, -5, -6, 14, 16, 18, -7, -8, -9, -10};
static constexpr int8_t kNVVP9MvFrTree[6] {-0, 2, -1, 4, -2, -3};
static constexpr int8_t kNVVP9SmallTokenTree[6] {0, 0, -0, 4, -1, -2};

static void nvVP9AdaptCoef(NVVP9Probs &p, const nvdec_vp9EntropyCounts_t &c, unsigned updateFactor) {
    for (unsigned t = 0; t < 4; ++t) {
        const unsigned (*cc)[2][6][6][4] = t == 0   ? c.countCoeffs
                                           : t == 1 ? c.countCoeffs8x8
                                           : t == 2 ? c.countCoeffs16x16
                                                    : c.countCoeffs32x32;
        for (unsigned i = 0; i < 2; ++i)
            for (unsigned j = 0; j < 2; ++j)
                for (unsigned k = 0; k < 6; ++k)
                    for (unsigned l = 0; l < (k == 0 ? 3U : 6U); ++l) {
                        const uint32_t *n = cc[i][j][k][l];
                        const uint32_t tokens[3] {n[0], n[1], n[2]};
                        const uint32_t eob = c.countEobs[t][i][j][k][l];
                        const uint32_t more[2] {n[3], eob > n[3] ? eob - n[3] : 0};
                        uint8_t *pr = p.coef[t][i][j][k][l];
                        nvVP9MergeProbs(kNVVP9SmallTokenTree, 2, pr, tokens, 24, updateFactor);
                        pr[0] = nvVP9MergeProb(pr[0], more[0], more[1], 24, updateFactor);
                    }
    }
}

static void nvVP9AdaptNonCoef(NVVP9Probs &p, const NVVP9Frame &f, const nvdec_vp9EntropyCounts_t &c) {
    for (unsigned i = 0; i < 4; ++i)
        p.isInter[i] = nvVP9AdaptBin(p.isInter[i], c.intra_inter_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        p.compMode[i] = nvVP9AdaptBin(p.compMode[i], c.comp_inter_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        p.compRef[i] = nvVP9AdaptBin(p.compRef[i], c.comp_ref_count[i]);
    for (unsigned i = 0; i < 5; ++i)
        for (unsigned j = 0; j < 2; ++j)
            p.singleRef[i][j] = nvVP9AdaptBin(p.singleRef[i][j], c.single_ref_count[i][j]);
    for (unsigned i = 0; i < 7; ++i) {
        const uint32_t v[4] {c.inter_mode_counts[i][1][0],
                             c.inter_mode_counts[i][2][0],
                             c.inter_mode_counts[i][0][0],
                             c.inter_mode_counts[i][2][1]};
        nvVP9AdaptTree(kNVVP9InterModeTree, p.interMode[i], v);
    }
    for (unsigned i = 0; i < 4; ++i)
        nvVP9AdaptTree(kNVVP9IntraModeTree, p.yMode[i], c.sb_ymode_counts[i]);
    for (unsigned i = 0; i < 10; ++i)
        nvVP9AdaptTree(kNVVP9IntraModeTree, p.uvMode[i], c.uv_mode_counts[i]);
    for (unsigned i = 0; i < 16; ++i)
        nvVP9AdaptTree(kNVVP9PartitionTree, p.partition[i], c.partition_counts[i]);
    for (unsigned i = 0; i < 3; ++i)
        p.skip[i] = nvVP9AdaptBin(p.skip[i], c.mbskip_count[i]);
    if (f.interpFilter == kNVVP9Switchable)
        for (unsigned i = 0; i < 4; ++i)
            nvVP9AdaptTree(kNVVP9InterpTree, p.interpFilter[i], c.switchable_interp_counts[i]);
    if (f.txMode == kNVVP9TxSelect) {
        for (unsigned i = 0; i < 2; ++i) {
            nvVP9AdaptTree(kNVVP9Tx8Tree, p.tx8[i], c.tx8x8_count[i]);
            nvVP9AdaptTree(kNVVP9Tx16Tree, p.tx16[i], c.tx16x16_count[i]);
            nvVP9AdaptTree(kNVVP9Tx32Tree, p.tx32[i], c.tx32x32_count[i]);
        }
    }
    const nvdec_nmv_context_counts &m = c.nmvcount;
    nvVP9AdaptTree(kNVVP9MvJointTree, p.mvJoint, m.joints);
    for (unsigned i = 0; i < 2; ++i) {
        p.mvSign[i] = nvVP9AdaptBin(p.mvSign[i], m.sign[i]);
        nvVP9AdaptTree(kNVVP9MvClassTree, p.mvClass[i], m.classes[i]);
        p.mvClass0Bit[i] = nvVP9AdaptBin(p.mvClass0Bit[i], m.class0[i]);
        for (unsigned j = 0; j < 10; ++j)
            p.mvBits[i][j] = nvVP9AdaptBin(p.mvBits[i][j], m.bits[i][j]);
        for (unsigned j = 0; j < 2; ++j)
            nvVP9AdaptTree(kNVVP9MvFrTree, p.mvClass0Fr[i][j], m.class0_fp[i][j]);
        nvVP9AdaptTree(kNVVP9MvFrTree, p.mvFr[i], m.fp[i]);
        if (f.allowHp) {
            p.mvClass0Hp[i] = nvVP9AdaptBin(p.mvClass0Hp[i], m.class0_hp[i]);
            p.mvHp[i] = nvVP9AdaptBin(p.mvHp[i], m.hp[i]);
        }
    }
}

bool nvVP9NeedsCounts(const NVVP9Frame &f) { return !f.errorResilient && !f.parallel && f.refreshContext; }

void NVVP9Tracker::finish(const NVVP9Frame &frame, const nvdec_vp9EntropyCounts_t &counts) {
    // Backward adaptation starts from the saved probabilities, before the compressed header.
    auto &fc = st.fc;
    auto &saved = st.ctx[frame.contextIdx];
    if (frame.frameIsIntra)
        memcpy(fc.coef, saved.coef, sizeof(fc.coef));
    else
        fc = saved;
    nvVP9AdaptCoef(fc, counts, !frame.frameIsIntra && frame.lastFrameType == kNVVP9Key ? 128 : 112);
    if (!frame.frameIsIntra)
        nvVP9AdaptNonCoef(fc, frame, counts);
    saved = fc;
}
