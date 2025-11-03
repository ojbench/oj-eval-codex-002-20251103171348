#include "src/include/int2048.h"
#include "src/int2048.cpp"
#include <cassert>
using sjtu::int2048;
int main(){
  int2048 a("123456789012345678901234567890");
  int2048 b("-99999999999999999999999999999");
  int2048 c = a + b; // 2345678901234567891234567891
  std::cout << c << "\n";
  int2048 d = a * int2048(2);
  std::cout << d << "\n";
  int2048 e = int2048("10") / int2048("3");
  std::cout << e << "\n"; // floor -> 3
  int2048 f = int2048("10") / int2048("-3");
  std::cout << f << "\n"; // floor -> -4
  int2048 g = int2048("-10") / int2048("3");
  std::cout << g << "\n"; // floor -> -4
  int2048 h = int2048("-10") / int2048("-3");
  std::cout << h << "\n"; // floor -> 3
  int2048 r = int2048("10") % int2048("-3");
  std::cout << r << "\n"; // remainder has sign of divisor -> -2
  return 0;
}
