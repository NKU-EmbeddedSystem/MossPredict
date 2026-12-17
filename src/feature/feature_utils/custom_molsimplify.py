"""
Extended mol3D class for custom geometry analysis methods.
"""
import os
import numpy as np
from itertools import permutations
from typing import Tuple
from molSimplify.Classes.globalvars import globalvars
from molSimplify.Classes.mol3D import mol3D
from molSimplify.Scripts.rmsd import kabsch_rmsd, kabsch_rotate
from get_coordination_info_v2 import get_coordination_info_v2
from molSimplify.Classes.globalvars import globalvars

class ExtendedMol3D(mol3D):
    """
    Extended version of mol3D class with custom geometry analysis methods.

    This class inherits from mol3D and allows for custom implementations
    of geometry analysis methods without modifying the original codebase.
    """

    def __init__(self, name='ABC', loc='', use_atom_specific_cutoffs=False):
        """
        Initialize ExtendedMol3D instance.

        Parameters
        ----------
        name : str, optional
            Name of the molecule (default: 'ABC')
        loc : str, optional
            Location/conformation information (default: '')
        use_atom_specific_cutoffs : bool, optional
            Whether to use atom-specific cutoffs (default: False)
        """
        # Call parent class __init__
        super().__init__(name=name, loc=loc, use_atom_specific_cutoffs=use_atom_specific_cutoffs)

    def dev_from_ideal_geometry_new(self, coord_points: np.ndarray,
                                     metal_coord: np.ndarray,
                                     ideal_polyhedron: np.ndarray) -> Tuple[float, float]:
        """
        Calculate the minimum RMSD between coordination points and an ideal polyhedron.

        This method skips the automatic coordination shell detection and uses
        user-provided coordinates directly.

        Parameters
        ----------
        coord_points : np.ndarray
            Coordinates of coordination points (N×3 array), where N is the coordination number.
            These can be actual atom coordinates or centroids of multidentate ligands.
        metal_coord : np.ndarray
            Coordinates of the metal center (3-element array).
        ideal_polyhedron : np.ndarray
            Reference coordinates for the ideal geometry (N×3 array).
            Typically normalized to unit sphere.

        Returns
        -------
        rmsd : float
            Minimum root mean square distance between the coordination geometry
            and the ideal polyhedron (in Angstroms).
        max_single_atom_deviation : float
            Maximum squared distance between any paired points in the best-fit
            configuration (in Angstroms²).

        Examples
        --------
        >>> # For an octahedral Fe complex
        >>> coord_points = np.array([[2.0, 0, 0], [0, 2.0, 0], [-2.0, 0, 0],
        ...                           [0, -2.0, 0], [0, 0, 2.0], [0, 0, -2.0]])
        >>> metal_coord = np.array([0.0, 0.0, 0.0])
        >>> ideal_oct = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0],
        ...                       [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        >>> rmsd, max_dev = mol.dev_from_ideal_geometry_new(coord_points, metal_coord, ideal_oct)
        """
        # Validate inputs
        if coord_points.shape[0] != ideal_polyhedron.shape[0]:
            raise ValueError(
                f'The coordination number differs: {coord_points.shape[0]} coordination points '
                f'vs {ideal_polyhedron.shape[0]} ideal polyhedron vertices.'
            )

        if coord_points.shape[1] != 3 or metal_coord.shape[0] != 3 or ideal_polyhedron.shape[1] != 3:
            raise ValueError('All coordinate arrays must have shape (N, 3) or (3,).')

        # Translate coordination points so metal is at origin
        positions = coord_points - metal_coord

        # Calculate distances from metal to each coordination point
        distances = np.linalg.norm(positions, axis=1)

        # Core RMSD calculation (from original dev_from_ideal_geometry Line 2198-2223)
        current_min = np.inf
        orders = permutations(range(len(ideal_polyhedron)))
        max_dist = 0

        ideal_positions = np.zeros([len(positions), 3])

        # For all possible assignments, find RMSD between ideal and actual structure
        for order in orders:
            for i in range(len(order)):
                # Scale each ideal vertex by the actual bond length
                # This preserves actual bond lengths and only optimizes angular distribution
                ideal_positions[i, :] = ideal_polyhedron[order[i]] * distances[i]

            # Use Kabsch algorithm to find optimal rotation and calculate RMSD
            rmsd_calc = kabsch_rmsd(ideal_positions, positions)

            if rmsd_calc < current_min:
                current_min = rmsd_calc
                # Calculate and store the maximum pairwise distance
                rot_ideal = kabsch_rotate(ideal_positions, positions)
                diff_matrix = rot_ideal - positions
                pairwise_dists = np.sum(diff_matrix**2, axis=1)
                max_dist = np.max(pairwise_dists)

        # Return minimum RMSD and maximum pairwise distance in that structure
        return current_min, max_dist

    def continuous_shape_measure_new(self, coord_points: np.ndarray,
                                      metal_coord: np.ndarray,
                                      ideal_polyhedron: np.ndarray) -> float:
        """
        Calculate the continuous shape measure (CShM) for coordination geometry.

        The CShM is defined as:
        CShM = min [ Σ||qi - pi|| / Σ||qi - q0|| ] × 100

        Where:
        - qi: actual structure vertices
        - pi: reference structure vertices (after Kabsch rotation)
        - q0: centroid of actual structure
        - Minimization is over all possible vertex pairings

        Parameters
        ----------
        coord_points : np.ndarray
            Coordinates of coordination points (N×3 array).
        metal_coord : np.ndarray
            Coordinates of the metal center (3-element array).
        ideal_polyhedron : np.ndarray
            Reference coordinates for the ideal geometry (N×3 array).
            Typically normalized to unit sphere.

        Returns
        -------
        min_cshm : float
            Continuous Shape Measure (0 = perfect match, 100 = maximum deviation).

        Examples
        --------
        >>> # For an octahedral complex
        >>> coord_points = np.array([[2.0, 0, 0], [0, 2.0, 0], [-2.0, 0, 0],
        ...                           [0, -2.0, 0], [0, 0, 2.0], [0, 0, -2.0]])
        >>> metal_coord = np.array([0.0, 0.0, 0.0])
        >>> ideal_oct = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0],
        ...                       [0, -1, 0], [0, 0, 1], [0, 0, -1]])
        >>> cshm = mol.continuous_shape_measure_new(coord_points, metal_coord, ideal_oct)
        """
        # Validate inputs
        if coord_points.shape[0] != ideal_polyhedron.shape[0]:
            raise ValueError(
                f'The coordination number differs: {coord_points.shape[0]} coordination points '
                f'vs {ideal_polyhedron.shape[0]} ideal polyhedron vertices.'
            )

        if coord_points.shape[1] != 3 or metal_coord.shape[0] != 3 or ideal_polyhedron.shape[1] != 3:
            raise ValueError('All coordinate arrays must have shape (N, 3) or (3,).')

        # Translate coordination points so metal is at origin
        positions = coord_points - metal_coord

        # Calculate distances from metal to each coordination point
        distances = np.linalg.norm(positions, axis=1)

        # Core CShM calculation (from original continuous_shape_measure Line 1668-1691)
        min_cshm = np.inf
        orders = permutations(range(len(ideal_polyhedron)))

        # Scale ideal polyhedron to have same average bond distance as actual structure
        scaled_polyhedron = ideal_polyhedron * np.mean(distances)

        ideal_positions = np.zeros([len(positions), 3])

        # For all possible assignments, find CShM between ideal and actual structure
        for order in orders:
            # Assign reference structure for pairwise matching
            for i in range(len(order)):
                ideal_positions[i, :] = scaled_polyhedron[order[i]]

            # Rotate reference structure onto actual positions using Kabsch
            ideal_positions_rotated = kabsch_rotate(ideal_positions, positions)

            # Calculate CShM: (sum of distances) / (sum of distances to centroid) × 100
            numerator = sum(
                np.vstack([
                    np.linalg.norm(positions[i] - ideal_positions_rotated[i])
                    for i in range(len(positions))
                ])
            )[0]

            centroid = np.mean(positions, axis=0)
            denominator = sum(
                np.vstack([
                    np.linalg.norm(positions[i] - centroid)
                    for i in range(len(positions))
                ])
            )[0]

            cshm = (numerator / denominator) * 100

            if cshm < min_cshm:
                min_cshm = cshm

        # Return minimum CShM
        return min_cshm

    def _parse_cor_info(self, cor_info):
        """
        Build per-Fe coordination coordinate sets from get_coordination_info_v2 output.

        Parameters
        ----------
        cor_info : list of dict
            Records from get_coordination_info_v2.

        Returns
        -------
        list of dict
            Each dict contains metal coordinates, coordination site coordinates,
            and bookkeeping metadata for a single Fe center.
        """
        if not cor_info:
            return []

        parsed_entries = []

        for entry in cor_info:
            fe_index = entry.get('fe_index')
            if fe_index is None:
                raise ValueError('Missing "fe_index" in cor_info entry.')
            fe_zero_idx = fe_index - 1
            metal_coord = self.getAtom(fe_zero_idx).coords()

            coord_points = []

            # σ-bonding neighbors contribute actual atom coordinates.
            for neighbor in entry.get('sigma_neighbors', []):
                atom_idx = neighbor.get('atom_idx')
                neighbor_zero_idx = atom_idx - 1
                coord_points.append(self.getAtom(neighbor_zero_idx).coords().copy())

            # π-ligands use atom centroids (midpoints for two-atom groups).
            for ligand in entry.get('pi_ligands', []):
                atom_indices = ligand.get('atoms', [])
                if not atom_indices:
                    continue
                zero_based = [atom_idx - 1 for atom_idx in atom_indices]

                if len(zero_based) == 1:
                    coords = self.getAtom(zero_based[0]).coords()
                    coord_points.append(coords.copy())
                elif len(zero_based) == 2:
                    coord1 = self.getAtom(zero_based[0]).coords()
                    coord2 = self.getAtom(zero_based[1]).coords()
                    # midpoint = (coord1 + coord2) / 2
                    midpoint = []
                    for a, b in zip(coord1, coord2):
                        midpoint.append((a + b) / 2)
                    coord_points.append(midpoint)
                
            parsed_entries.append(
                {
                    "metal_coord": np.array(metal_coord),
                    "coord_points": np.array(coord_points),
                }
            )

        return parsed_entries

    
    def get_geometry_type_distance_new(self, cor_info, max_dev=1e6, close_dev=1e-2, cshm=False):
        """
        Classify the coordination geometry for each Fe center described in cor_info.

        Parameters
        ----------
        cor_info : list of dict
            Output of get_coordination_info_v2.
        max_dev : float, optional
            Maximum RMSD threshold before labeling as unknown. Default is 1e6.
        close_dev : float, optional
            RMSD tolerance for marking geometries as close and using max deviation tie-breaker.
        cshm : bool, optional
            Whether to calculate the continuous shape measure for each geometry.

        Returns
        -------
        list of dict
            Per-Fe geometry classification summaries.
        """
        parsed_entries = self._parse_cor_info(cor_info)

        all_geometries = globalvars().get_all_geometries()
        all_polyhedra = globalvars().get_all_polyhedra()
        summary = {}

        results = []
        for entry in parsed_entries:
            coord_points = entry['coord_points']
            metal_coord = entry['metal_coord']
            num_coord = coord_points.shape[0]

            summary = {}
            geometry = "unknown"
            current_rmsd = max_dev
            close_rmsds = False

            if num_coord not in list(all_geometries.keys()):
                results = {
                    "geometry": "unknown",
                    "rmsd": np.nan,
                    "summary": {},
                    # "hapticity": hapt,
                    "close_rmsds": False
                }
                return results



            # if num_coord in all_geometries:
            for geotype in all_geometries[num_coord]:
                ideal_polyhedron = all_polyhedra[geotype]
                rmsd_calc, max_dist = self.dev_from_ideal_geometry_new(
                    coord_points, metal_coord, ideal_polyhedron
                )
                if cshm:
                    cshm_value = self.continuous_shape_measure_new(
                        coord_points, metal_coord, ideal_polyhedron
                    )
                    summary[geotype] = {
                        'rmsd': rmsd_calc,
                        'max_single_atom_deviation': max_dist,
                        'continuous_shape_measure': cshm_value
                    }
                else:
                    summary[geotype] = {
                        'rmsd': rmsd_calc,
                        'max_single_atom_deviation': max_dist
                    }

            for geotype, metrics in summary.items():
                candidate_rmsd = metrics['rmsd']
                if candidate_rmsd < (current_rmsd + close_dev):
                    if np.abs(candidate_rmsd - current_rmsd) < close_dev:
                        close_rmsds = True
                        prev_max = summary[geometry]['max_single_atom_deviation'] if geometry in summary else np.inf
                        if metrics['max_single_atom_deviation'] < prev_max:
                            current_rmsd = candidate_rmsd
                            geometry = geotype
                    else:
                        current_rmsd = candidate_rmsd
                        geometry = geotype
            result_rmsd = current_rmsd


            results.append({
                # 'fe_index': entry['fe_index'],
                'coordination_points': coord_points,
                'metal_coord': metal_coord,
                'coordination_number': num_coord,
                'geometry': geometry,
                'rmsd': result_rmsd if geometry != "unknown" else np.nan,
                'summary': summary,
                'close_rmsds': close_rmsds,
            })

        return results


def custom_molsimplify(mol_path):
    xyz_root_path = "examples/structures"
    filename = os.path.basename(mol_path) 
    filename, ext = os.path.splitext(filename)
    mol_obj = ExtendedMol3D()
    mol_obj.readfromxyz(f"{xyz_root_path}/{filename}.xyz")

    cor_info = get_coordination_info_v2(mol_path)
    # print(cor_info)
    geom_info = mol_obj.get_geometry_type_distance_new(cor_info, cshm=True)
    # print(geom_info)

    return geom_info





if __name__ == "__main__":
    # from get_coordination_info_v2 import get_coordination_info_v2

    # info = get_coordination_info_v2("examples/structures")

    # print(info)

    # mol = ExtendedMol3D()
    # mol.get_geometry_type_distance_new(info)
    

    # custom_molsimplify("examples/structures")

    import os
    MOL_DIR = "examples/structures"
    for fname in sorted(f for f in os.listdir(MOL_DIR) if f.lower().endswith(".mol")):
        custom_molsimplify(f"{MOL_DIR}/{fname}")

        


    