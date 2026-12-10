from __future__ import annotations
from enum import Enum as enum

class ExvModel(enum):
    simple = "simple"
    # average = "average"
    fraser = "fraser"
    # grid_base = "grid-base"
    # grid_scalable = "grid-scalable"
    grid = "grid"
    # crysol = "crysol"
    # foxs = "foxs"
    # pepsi = "pepsi"
    # waxsis = "waxsis"
    vacuum = "vacuum"
    none = "none"

    @staticmethod
    def validate(model: ExvModel | str) -> ExvModel:
        if not isinstance(model, ExvModel):
            try:
                model = ExvModel(str(model).lower())
            except ValueError:
                raise ValueError(f"Invalid ExvModel: {model}. Valid models are: {[m.value for m in ExvModel]}")
        return model

class ExvTable(enum):
    traube = "traube"
    voronoi_implicit_H = "voronoi_implicit_h"
    voronoi_explicit_H = "voronoi_explicit_h"
    minimum_fluctutation_implicit_H = "minimum_fluctuation_implicit_h"
    minimum_fluctutation_explicit_H = "minimum_fluctuation_explicit_h"
    vdw = "vdw"

    @staticmethod
    def alternate_names() -> list[str]:
        return ["voronoi", "mf"]

    @staticmethod
    def validate(table: ExvTable | str) -> ExvTable:
        if not isinstance(table, ExvTable):
            table = table.lower()
            match table: # match alternate names
                case "voronoi": table = ExvTable.voronoi_implicit_H
                case "mf": table = ExvTable.minimum_fluctutation_implicit_H
            try:
                table = ExvTable(table)
            except ValueError:
                raise ValueError(f"Invalid ExvTable: {table}. Valid tables are: {[t.value for t in ExvTable]}")
        return table

class WaterModel(enum):
    radial = "radial" 
    axes = "axes" 
    none = "none"

    @staticmethod
    def validate(model: WaterModel | str) -> WaterModel:
        if not isinstance(model, WaterModel):
            try:
                model = WaterModel(str(model).lower())
            except ValueError:
                raise ValueError(f"Invalid WaterModel: {model}. Valid models are: {[m.value for m in WaterModel]}")
        return model

class WeightedBins(enum):
    """Value of the "weighted_bins" setting; auto lets the backend decide per molecule."""
    true = "true"
    false = "false"
    auto = "auto"

class Radiation(enum):
    """The probe of the scattering experiment."""
    xray = "xray"
    neutron = "neutron"

    @staticmethod
    def validate(radiation: Radiation | str) -> Radiation:
        if not isinstance(radiation, Radiation):
            try:
                radiation = Radiation(str(radiation).lower().replace("-", ""))
            except ValueError:
                raise ValueError(f"Invalid Radiation: {radiation}. Valid values are: {[r.value for r in Radiation]}")
        return radiation

class Hydrogens(enum):
    """The hydrogens a structure is read with."""
    explicit = "explicit" # the hydrogens of the structure file
    implicit = "implicit" # implicit hydrogens on the atoms that carry them, in place of those of the file
    none = "none"         # no hydrogens

    @classmethod
    def _missing_(cls, value):
        return cls.explicit if value == "keep" else None

    @staticmethod
    def validate(hydrogens: Hydrogens | str) -> Hydrogens:
        if not isinstance(hydrogens, Hydrogens):
            try:
                hydrogens = Hydrogens(str(hydrogens).lower())
            except ValueError:
                raise ValueError(f"Invalid Hydrogens: {hydrogens}. Valid values are: {[h.value for h in Hydrogens]}")
        return hydrogens
