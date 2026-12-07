// SPDX-FileCopyrightText: Copyright © duneuro contributors, see file LICENSE.md in module root
// SPDX-License-Identifier: LicenseRef-GPL-2.0-only-with-duneuro-exception OR LGPL-3.0-or-later
//
// Standalone regression test for two MEG subtraction postprocessing defects:
//   1. FittedSubtractionSourceModel::postProcessMEG omitted the heterogeneous patch
//      volume term `fluxFromPatchVolume` whenever `restrict = false` allowed the patch
//      to cross a conductivity interface (e.g. brain -> CSF for a superficial dipole).
//   2. LocalSubtractionSourceModel::intorderPatchFlux computed (a/d)^2 instead of (d/a)^2,
//      inverting the adaptive quadrature table so touching/near-singular elements received
//      order 8 instead of order 20 while far elements received order 20 instead of order 8.
//
// Uses only DUNEuro's shipped `example_data/tet_mesh.msh`, `tet_conductivities.txt`, and
// `tet_dipole_superficial.txt`. Fails on unpatched DUNEuro; passes after applying
// `duneuro-meg-bugfixes.patch`.

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <dune/common/fvector.hh>
#include <dune/common/parametertree.hh>

#include <duneuro/common/function.hh>
#include <duneuro/driver/driver_factory.hh>
#include <duneuro/io/dipole_reader.hh>
#include <duneuro/test/test_utilities.hh>

namespace {

using Scalar = double;
constexpr int dim = 3;

void makeSphereCoils(std::vector<Dune::FieldVector<Scalar, dim>>& coils,
                     std::vector<std::vector<Dune::FieldVector<Scalar, dim>>>& projections)
{
  const Dune::FieldVector<Scalar, dim> sphereCenter = {127.0, 127.0, 127.0};
  const std::size_t polarFrequency = 3;
  const std::size_t azimuthFrequency = 4;
  const std::size_t nrCoils = (polarFrequency - 1) * azimuthFrequency;
  const Scalar radius = 100.0;
  const Scalar pi = 3.14159265358979323846;

  coils.resize(nrCoils);
  projections.resize(nrCoils);
  for (std::size_t i = 0; i < azimuthFrequency; ++i) {
    for (std::size_t j = 1; j < polarFrequency; ++j) {
      Dune::FieldVector<Scalar, dim> p;
      p[0] = radius * std::sin(j * (pi / polarFrequency)) * std::cos(i * (2 * pi / azimuthFrequency));
      p[1] = radius * std::sin(j * (pi / polarFrequency)) * std::sin(i * (2 * pi / azimuthFrequency));
      p[2] = radius * std::cos(j * (pi / polarFrequency));
      p += sphereCenter;
      const std::size_t idx = i * (polarFrequency - 1) + j - 1;
      coils[idx] = p;
      projections[idx].clear();
      for (std::size_t k = 0; k < dim; ++k) {
        Dune::FieldVector<Scalar, dim> axis(0.0);
        axis[k] = 1.0;
        projections[idx].push_back(axis);
      }
    }
  }
}

Dune::ParameterTree baseDriverConfig(const std::string& dataDir)
{
  Dune::ParameterTree cfg;
  cfg["volume_conductor.grid.filename"] = dataDir + "/tet_mesh.msh";
  cfg["volume_conductor.tensors.filename"] = dataDir + "/tet_conductivities.txt";
  cfg["solver.reduction"] = "1e-14";
  cfg["solver.edge_norm_type"] = "houston";
  cfg["solver.penalty"] = "20";
  cfg["solver.scheme"] = "sipg";
  cfg["solver.weights"] = "tensorOnly";
  cfg["type"] = "fitted";
  cfg["solver_type"] = "cg";
  cfg["element_type"] = "tetrahedron";
  cfg["post_process"] = "false";
  cfg["subtract_mean"] = "true";
  cfg["post_process_meg"] = "true";
  cfg["meg.type"] = "physical";
  cfg["meg.intorderadd"] = "5";
  return cfg;
}

std::vector<Scalar> solveMeg(const Dune::ParameterTree& driverCfg,
                             const duneuro::Dipole<Scalar, dim>& dipole,
                             const std::vector<Dune::FieldVector<Scalar, dim>>& coils,
                             const std::vector<std::vector<Dune::FieldVector<Scalar, dim>>>& projections)
{
  auto driver = duneuro::DriverFactory<dim>::make_driver(driverCfg);
  auto sol = driver->makeDomainFunction();
  driver->solveEEGForward(dipole, *sol, driverCfg);
  driver->setCoilsAndProjections(coils, projections);
  return driver->solveMEGForward(*sol, driverCfg);
}

} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);

  const std::string dataDir = (argc > 1) ? std::string(argv[1]) : "example_data";
  const auto dipoles = duneuro::DipoleReader<Scalar, dim>::read(dataDir + "/tet_dipole_superficial.txt");
  const auto dipole = dipoles.at(0);

  std::vector<Dune::FieldVector<Scalar, dim>> coils;
  std::vector<std::vector<Dune::FieldVector<Scalar, dim>>> projections;
  makeSphereCoils(coils, projections);

  // --- Reference: local subtraction with fixed high-order patch quadrature (order 20) ---
  auto cfgLocalFixed20 = baseDriverConfig(dataDir);
  cfgLocalFixed20["source_model.type"] = "local_subtraction";
  cfgLocalFixed20["source_model.intorderadd_eeg_patch"] = "0";
  cfgLocalFixed20["source_model.intorderadd_eeg_boundary"] = "0";
  cfgLocalFixed20["source_model.intorderadd_eeg_transition"] = "0";
  cfgLocalFixed20["source_model.intorder_meg_patch"] = "20";
  cfgLocalFixed20["source_model.intorder_meg_boundary"] = "6";
  cfgLocalFixed20["source_model.intorder_meg_transition"] = "5";
  cfgLocalFixed20["source_model.restrict"] = "false";
  cfgLocalFixed20["source_model.initialization"] = "single_element";
  cfgLocalFixed20["source_model.extensions"] = "vertex vertex";

  // --- Regression 1: full subtraction restrict=false on superficial dipole ---
  // With extensions="vertex vertex", restrict=false lets the patch cross the brain/CSF interface.
  // Omitting fluxFromPatchVolume causes ~10% error against converged local_subtraction(20)
  // (up to 882% on realistic 6-compartment meshes); restoring fluxFromPatchVolume reduces this
  // error below 0.5%.
  auto cfgSubRestrictFalse = baseDriverConfig(dataDir);
  cfgSubRestrictFalse["source_model.type"] = "subtraction";
  cfgSubRestrictFalse["source_model.intorderadd"] = "3";
  cfgSubRestrictFalse["source_model.intorderadd_lb"] = "4";
  cfgSubRestrictFalse["source_model.restrict"] = "false";
  cfgSubRestrictFalse["source_model.initialization"] = "single_element";
  cfgSubRestrictFalse["source_model.extensions"] = "vertex vertex";

  // --- Regression 2: local subtraction adaptive intorderPatchFlux (0) vs fixed order 20 ---
  // With restrict=false on the superficial dipole, touching/near-interface patch elements
  // contain the 1/r^2 singularity of grad(u_infty) and require order 20. Inverting (d/a)^2
  // to (a/d)^2 assigns order 8 to touching elements, causing ~0.6% deviation on this coarse
  // sphere (up to 73.7% on realistic 6-compartment tangential OPM derivatives).
  auto cfgLocalAdaptive = cfgLocalFixed20;
  cfgLocalAdaptive["source_model.intorder_meg_patch"] = "0";

  const auto megLocalFixed20 = solveMeg(cfgLocalFixed20, dipole, coils, projections);
  const auto megSubRestrictFalse = solveMeg(cfgSubRestrictFalse, dipole, coils, projections);
  const auto megLocalAdaptive = solveMeg(cfgLocalAdaptive, dipole, coils, projections);

  const Scalar errBug1 = duneuro::relativeError<Scalar>(megSubRestrictFalse, megLocalFixed20);
  const Scalar errBug2 = duneuro::relativeError<Scalar>(megLocalAdaptive, megLocalFixed20);
  std::cout << "[Bug 1] subtraction restrict=false vs local_subtraction(20) relError = "
            << errBug1 << std::endl;
  std::cout << "[Bug 2] local_subtraction adaptive(0) vs fixed(20) relError = "
            << errBug2 << std::endl;

  const bool pass1 = errBug1 < 1e-2;
  const bool pass2 = errBug2 < 1e-3;
  std::cout << "PASS_BUG1=" << pass1 << " PASS_BUG2=" << pass2 << std::endl;
  return (pass1 && pass2) ? EXIT_SUCCESS : EXIT_FAILURE;
}
