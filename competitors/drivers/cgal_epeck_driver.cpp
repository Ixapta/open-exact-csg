// Optional out-of-process driver for CGAL 6.1 to 6.3; the benchmark runner checks the version.
// Usage: driver --identify | driver (corefinement|nef) OPERATION a.off b.off out.off
// Coordinates are exact: n or n/d.
#include <CGAL/version.h>
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Nef_polyhedron_3.h>
#include <CGAL/Polygon_mesh_processing/corefinement.h>
#include <CGAL/Polygon_mesh_processing/polygon_mesh_to_polygon_soup.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/boost/graph/convert_nef_polyhedron_to_polygon_mesh.h>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using Kernel = CGAL::Exact_predicates_exact_constructions_kernel;
using Point = Kernel::Point_3;
using Mesh = CGAL::Surface_mesh<Point>;
using Nef = CGAL::Nef_polyhedron_3<Kernel>;
using Points = std::vector<Point>;
using Faces = std::vector<std::vector<std::size_t>>;
namespace PMP = CGAL::Polygon_mesh_processing;

void check(bool ok, const char* what) {
  if (ok) return;
  std::cerr << what << '\n';
  std::exit(2);
}

Mesh read_mesh(const char* path) {
  std::ifstream in(path);
  std::string magic;
  std::size_t nv = 0, nf = 0, k = 0;
  check((in >> magic >> nv >> nf >> k) && magic == "OFF", "bad header");
  Mesh mesh;
  using Id = Mesh::Vertex_index;
  for (Kernel::FT x, y, z; mesh.number_of_vertices() < nv; mesh.add_vertex(Point(x, y, z)))
    check(!!(in >> x >> y >> z), "bad vertex");
  for (std::size_t a = 0, b = 0, c = 0; nf > 0; --nf) {
    check((in >> k >> a >> b >> c) && k == 3 && a < nv && b < nv && c < nv, "bad face");
    check(mesh.add_face(Id(a), Id(b), Id(c)) != Mesh::null_face(), "bad topology");
  }
  return mesh;
}

// Lazy numbers print rounded.
void write_mesh(const char* path, const Points& points, const Faces& faces) {
  std::ofstream out(path, std::ios::binary);
  out << "OFF\n" << points.size() << ' ' << faces.size() << " 0\n";
  for (const Point& p : points)
    out << CGAL::exact(p.x()) << ' ' << CGAL::exact(p.y()) << ' ' << CGAL::exact(p.z()) << '\n';
  for (const auto& f : faces)
    out << f.size() << ' ' << f[0] << ' ' << f[1] << ' ' << f[2] << '\n';
  check(!!out.flush(), "write failed");
}

void corefine(const std::string& op, Mesh& a, Mesh& b, Points& points, Faces& faces) {
  Mesh out;
  check((op == "union" && PMP::corefine_and_compute_union(a, b, out)) ||
            (op == "intersection" && PMP::corefine_and_compute_intersection(a, b, out)) ||
            (op == "difference" && PMP::corefine_and_compute_difference(a, b, out)),
        "corefinement failed");
  PMP::polygon_mesh_to_polygon_soup(out, points, faces);
}

Nef combine(const std::string& op, const Nef& a, const Nef& b) {
  if (op == "union") return a + b;
  if (op == "intersection") return a * b;
  if (op == "difference") return a - b;
  check(op == "symmetric_difference", "unsupported operation");
  return a ^ b;
}

int main(int argc, char** argv) {
  const std::string mode = argc > 1 ? argv[1] : "";
  if (mode == "--identify") {
    std::cout << "ixapta-driver cgal-epeck " << CGAL_VERSION_STR << " kernel EPECK\n";
    return 0;
  }
  check(argc == 6 && (mode == "corefinement" || mode == "nef"), "bad arguments");
  Mesh a = read_mesh(argv[3]), b = read_mesh(argv[4]);
  Points points;
  Faces faces;
  if (mode == "nef")
    CGAL::convert_nef_polyhedron_to_polygon_soup(
        combine(argv[2], Nef(a), Nef(b)).regularization(), points, faces, true);
  else
    corefine(argv[2], a, b, points, faces);
  write_mesh(argv[5], points, faces);
  std::cout << "ixapta-solver " << mode << '\n';
}
