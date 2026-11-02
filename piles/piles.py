from pathlib import Path
import argparse
import os, sys

from python.model      import Pile
from python.parameters import *
from python.utilities  import *

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  
from plotstyle import C


def main():

    DIR_FIGURES.mkdir(parents=True, exist_ok=True) 
    DIR_OPENMC.mkdir(parents=True, exist_ok=True) 

    parser = argparse.ArgumentParser(description=f"Choose ONE run type with -r flag: ['tallies', 'volume', 'plot']. Choose blankets with -b flag, multiple separated by spaces: {BLANKETS}. Choose fertile isotopes with -i flag, multiple separated by spaces: {ISOTOPES}")

    parser.add_argument("-r", "--run_type", 
                        type=str, default='tallies', 
                        help="Specify run type: ['tallies', 'volume', 'plot']" )

    parser.add_argument("-b", "--blankets", 
                        type=str, nargs="+", default=BLANKETS,
                        help=f"Specify blankets, separated by space, among this list: {BLANKETS}" )

    parser.add_argument("-i", "--isotopes", 
                        type=str, nargs="+", default=ISOTOPES,
                        help=f"Specify fertile isotopes, separated by space, among this list: {ISOTOPES}" )
    
    parser.add_argument("-f", "--loadings",
                        type=float, nargs="+", default=FERTILE_KGM3,
                        help=f"Specify fertile loadings in kg/m3 (default: {FERTILE_KGM3})")

    parser.add_argument("-pc", "--pile_codes", 
                        type=str, nargs="+", 
                        choices=[f"{category}{calculation:02d}" for category in "ab" for calculation in range(1, 5)],
                        help="A: isolated pile. B: pile in Excalibur. Calculations: 01–04." )

    parser.add_argument("-pf", "--pile_faces", 
                        type=float, nargs="+", default=PILE_FACE,
                        help="Specify pile face length in cm (default: {PILE_FACE})" )

    parser.add_argument("-pd", "--pile_depths", 
                        type=float, nargs="+", default=PILE_DEPTH,
                        help="Specify pile depth in cm (default: {PILE_DEPTH})" )

    parser.add_argument("-td", "--target_dist", 
                        type=float, default=TARGET_DIST[PILE_FACE],
                        help="Specify distance of pile from D-T source in cm (default: {TARGET_DIST[PILE_FACE]}, min: 61.0 cm)" )

    parser.add_argument("-t", "--temp",
                        type=float, default=TEMP_K,
                        help="Specify breeder temperature in Kelvin. Use 294 K for room temp to match ENDF lookups. (default: {TEMP_K})")

    parser.add_argument("-np", "--n_particles", 
                        type=lambda x: int(float(x)), default=N_PARTICLES,
                        help=f"Specify number of particles in integer scientific notation, e.g. 1e6" )
    
    parser.add_argument("-nc", "--n_cycles", 
                        type=lambda x: int(float(x)), default=N_CYCLES,
                        help=f"Specify number of cycles in integers, e.g. 25" )
    
    parser.add_argument("--no_xml", 
                        dest="print_xml", action="store_false",
                        help="Disable printing model.xml files")
    
    parser.add_argument("--no_run", 
                        dest="run_openmc", action="store_false",
                        help="Disable running the OpenMC calculation")

    # Set defaults for the 'dest' targets above so they are True unless the flag is used
    parser.set_defaults(print_xml=True, run_openmc=True, run_debug=True)

    args = parser.parse_args()


    if args.run_type == "plot":

        for pile_code in args.pile_codes:
            for pile_face in args.pile_faces:
                for pile_depth in args.pile_depths:
                    for blanket in args.blankets:
                        for fertile_isotope in args.isotopes:
                            for fertile_kgm3 in args.loadings:
                                current_run = Pile(pile_code=pile_code,
                                                pile_face=pile_face,
                                                pile_depth=pile_depth,
                                                temp_k=args.temp,
                                                target_dist=args.target_dist,
                                                    breeder=blanket,
                                            fertile_isotope=fertile_isotope,
                                                fertile_kgm3=fertile_kgm3,
                                                    run_type="plot",
                                                n_particles=args.n_particles,
                                                    n_cycles=args.n_cycles,
                                                run_openmc=args.run_openmc,)
                                current_run.plot()


    elif args.run_type == 'tallies':

        for pile_code in args.pile_codes:
            for pile_face in args.pile_faces:
                for pile_depth in args.pile_depths:
                    for blanket in args.blankets:  # ['FLiBe', 'DCLL', 'HCPB', 'ARC', 'ARCB']  # make each blanket str match class name
                        for fertile_isotope in args.isotopes:
                            for fertile_kgm3 in args.loadings: 
                                current_run = Pile(pile_code=pile_code,
                                                pile_face=pile_face,
                                                pile_depth=pile_depth,
                                                temp_k=args.temp,
                                                target_dist=args.target_dist,
                                                breeder=blanket,
                                                fertile_isotope=fertile_isotope,
                                                fertile_kgm3=fertile_kgm3, 
                                                run_type='tallies',
                                                n_particles=args.n_particles,
                                                n_cycles=args.n_cycles,
                                                print_xml=args.print_xml,
                                                run_openmc=args.run_openmc,
                                                run_debug=args.run_debug,)

                                print(f"Check if '{current_run.path}' exists: {os.path.isdir(current_run.path)}")

                                current_run.compile()
                                statepoint = current_run.openmc()
                                
                                if statepoint is not None:
                                    current_run.extract_tallies(statepoint)
                                
                            print(f"Collating tallies for {blanket} {fertile_isotope} at {current_run.temp_k}")
                            # collate_tallies(blanket, fertile_isotope, current_run.breeder_enrich, current_run.temp_k, current_run.breeder_volume)




if __name__ == '__main__':
    main()

