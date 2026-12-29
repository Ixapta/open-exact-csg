// Optional out-of-process driver for igl::copyleft::cgal::mesh_boolean on EPECK coordinates.
// The build must define IXAPTA_LIBIGL_VERSION, a string literal, from the package,
// because libigl has no version macro. The benchmark runner refuses "unknown".
// Usage: driver --identify | driver OPERATION a.off b.off out.off
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <igl/copyleft/cgal/mesh_boolean.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#ifndef IXAPTA_LIBIGL_VERSION
#define IXAPTA_LIBIGL_VERSION "unknown"
#endif

using FT = CGAL::Exact_predicates_exact_constructions_kernel::FT;
using Points = Eigen::Matrix<FT, Eigen::Dynamic, Eigen::Dynamic>;
using Faces = Eigen::MatrixXi;

void check(bool ok, const char* what) {
  if (ok) return;
  std::cerr << what << '\n';
  std::exit(2);
}

void read_mesh(const char* path, Points& points, Faces& faces) {
  std::ifstream in(path);
  std::string magic;
  int nv = 0, nf = 0, k = 0;
  check((in >> magic >> nv >> nf >> k) && magic == "OFF" && nv > 0 && nf > 0, "bad header");
  points.resize(nv, 3);
  faces.resize(nf, 3);
  for (int i = 0; i < 3 * nv; ++i)
    check(!!(in >> points(i / 3, i % 3)), "bad vertex");
  for (int i = 0; i < nf; ++i)
    check((in >> k >> faces(i, 0) >> faces(i, 1) >> faces(i, 2)) && k == 3, "bad face");
  check(faces.minCoeff() >= 0 && faces.maxCoeff() < nv, "bad index");
}

// Lazy numbers print rounded.
void write_mesh(const char* path, const Points& points, const Faces& faces) {
  std::ofstream out(path, std::ios::binary);
  out << "OFF\n" << points.rows() << ' ' << faces.rows() << " 0\n";
  for (int i = 0; i < points.rows(); ++i)
    for (int j = 0; j < 3; ++j) out << CGAL::exact(points(i, j)) << (j == 2 ? '\n' : ' ');
  for (int i = 0; i < faces.rows(); ++i)
    out << "3 " << faces(i, 0) << ' ' << faces(i, 1) << ' ' << faces(i, 2) << '\n';
  check(!!out.flush(), "write failed");
}

int main(int argc, char** argv) {
  if (argc == 2 && std::string(argv[1]) == "--identify") {
    std::cout << "ixapta-driver libigl-mesh-boolean " << IXAPTA_LIBIGL_VERSION
              << " kernel EPECK\n";
    return 0;
  }
  const std::map<std::string, igl::MeshBooleanType> operations = {
      {"union", igl::MESH_BOOLEAN_TYPE_UNION},
      {"intersection", igl::MESH_BOOLEAN_TYPE_INTERSECT},
      {"difference", igl::MESH_BOOLEAN_TYPE_MINUS},
      {"symmetric_difference", igl::MESH_BOOLEAN_TYPE_XOR}};
  check(argc == 5 && operations.count(argv[1]) == 1, "bad arguments");
  Points va, vb, vc;
  Faces fa, fb, fc;
  read_mesh(argv[2], va, fa);
  read_mesh(argv[3], vb, fb);
  check(igl::copyleft::cgal::mesh_boolean(va, fa, vb, fb, operations.at(argv[1]), vc, fc),
        "mesh_boolean rejected the input");
  write_mesh(argv[4], vc, fc);
  std::cout << "ixapta-solver mesh_boolean\n";
}
