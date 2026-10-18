import numpy as np
import openmc

from python.parameters import *
from python.utilities  import *


class Material:

    def build_materials(self):       

        if self.breeder == 'flibe':

            self.m_breeder = openmc.Material(name='2(LiF)-BeF2', temperature=self.temp_k)
            self.m_breeder.set_density('g/cm3', density_flibe(self.temp_k))
            self.m_breeder.add_elements_from_formula('F4Li2Be', 'ao', 
                                              enrichment_target='Li6', 
                                              enrichment_type='ao',  
                                              enrichment=self.li_enrich)

        elif self.breeder == 'teflon':

            self.m_breeder = openmc.Material(name='Teflon (PTFE)', temperature=self.temp_k)
            self.m_breeder.set_density('g/cm3', density_teflon(self.temp_k))
            self.m_breeder.add_elements_from_formula('C2F4', 'ao')

        elif self.breeder == 'grph':

            self.m_breeder = openmc.Material(name='Graphite', temperature=self.temp_k)
            self.m_breeder.set_density('g/cm3', DENSITY['grph'])
            self.m_breeder.add_elements_from_formula('C', 'ao')

        elif self.breeder == 'cllif':

            self.m_breeder = openmc.Material(name='LiF-ClF2', temperature=self.temp_k)
            self.m_breeder.set_density('g/cm3', DENSITY['cllif'])
            self.m_breeder.add_elements_from_formula('F3LiCl', 'ao', 
                                              enrichment_target='Li6', 
                                              enrichment_type='ao',  
                                              enrichment=self.li_enrich)


        # TRISO particle

        self.m_buff = openmc.Material(name='Buffer')
        self.m_buff.set_density('g/cm3', 1.0)
        self.m_buff.add_element('C', 1.0)
        self.m_buff.add_s_alpha_beta('c_Graphite')

        self.m_PyC1 = openmc.Material(name='PyC1')
        self.m_PyC1.set_density('g/cm3', 1.90)
        self.m_PyC1.add_element('C', 1.0)
        self.m_PyC1.add_s_alpha_beta('c_Graphite')

        self.m_PyC2 = openmc.Material(name='PyC2')
        self.m_PyC2.set_density('g/cm3', 1.87)
        self.m_PyC2.add_element('C', 1.0)
        self.m_PyC2.add_s_alpha_beta('c_Graphite')

        self.m_SiC = openmc.Material(name='SiC')
        self.m_SiC.set_density('g/cm3', 3.20)
        self.m_SiC.add_element('C', 0.5)
        self.m_SiC.add_element('Si', 0.5)

        self.m_grph = openmc.Material()
        self.m_grph.set_density('g/cm3', 1.1995)
        self.m_grph.add_element('C', 1.0)
        self.m_grph.add_s_alpha_beta('c_Graphite')


        # Breeder and fertile material mixed in the blanket breeding regions 
        if self.fertile_isotope == 'U238':

            self.m_xf4 = openmc.Material(name='fertile', temperature=self.temp_k)
            self.m_xf4.add_elements_from_formula('UF4','ao') # 'ao' here refers to 1:4 atomic ratio of U:F in UF4
            self.m_xf4.set_density('g/cm3', DENSITY['UF4']) 

            self.m_xo2 = openmc.Material(name='fertile', temperature=self.temp_k)
            # self.m_xo2.add_elements_from_formula('UO2','ao') # 'ao' here refers to 1:4 atomic ratio of U:O in UO2
            self.m_xo2.set_density('g/cm3', DENSITY['UO2']) 

            # UO2 at 365 days passive decay from TEST001
            self.m_xo2.add_nuclide('U234',     8.999988e-05)
            self.m_xo2.add_nuclide('U235',     1.012401e-02)
            self.m_xo2.add_nuclide('U236',     4.600004e-05)
            self.m_xo2.add_nuclide('U238',     3.230723e-01)
            self.m_xo2.add_nuclide('Pa231',    9.921975e-12)
            # self.m_xo2.add_nuclide('Pa234',    8.842365e-17)
            # self.m_xo2.add_nuclide('Pa234_m1', 1.593331e-16)
            self.m_xo2.add_nuclide('Th227',    2.067042e-19)
            self.m_xo2.add_nuclide('Th230',    2.539318e-10)
            self.m_xo2.add_nuclide('Th231',    4.187774e-14)
            self.m_xo2.add_nuclide('Th232',    1.360503e-12)
            self.m_xo2.add_nuclide('Th234',    4.770919e-12)
            self.m_xo2.add_nuclide('Ac227',    1.033607e-16)
            self.m_xo2.add_nuclide('Ra223',    1.166859e-19)
            self.m_xo2.add_nuclide('Ra226',    1.166534e-15)
            self.m_xo2.add_nuclide('Pb207',    7.706896e-19)
            # self.m_xo2.add_nuclide('Pb210',    1.596425e-19)
            self.m_xo2.add_nuclide('O16',      6.650477e-01)
            self.m_xo2.add_nuclide('O17',      2.530003e-04)
            self.m_xo2.add_nuclide('O18',      1.367001e-03)
            self.m_xo2.add_nuclide('He4',      3.153446e-10)

        elif self.fertile_isotope == 'Th232':

            self.m_xf4 = openmc.Material(name='fertile', temperature=self.temp_k)
            self.m_xf4.add_elements_from_formula('ThF4','ao') # 'ao' here refers to 1:4 atomic ratio of Th:F in ThF4
            self.m_xf4.set_density('g/cm3', DENSITY['ThF4']) 

            self.m_xo2 = openmc.Material(name='fertile', temperature=self.temp_k)
            # self.m_xo2.add_elements_from_formula('ThO2','ao') # 'ao' here refers to 1:4 atomic ratio of Th:O in ThO2
            self.m_xo2.set_density('g/cm3', DENSITY['ThO2']) 

            # ThO2 at 365 days passive decay from TEST001
            self.m_xo2.add_nuclide('Th228', 8.434808e-13)
            self.m_xo2.add_nuclide('Th232', 3.333330e-01)
            self.m_xo2.add_nuclide('Ac228', 1.887215e-15)
            self.m_xo2.add_nuclide('Ra224', 4.303766e-15)
            self.m_xo2.add_nuclide('Ra228', 1.548210e-11)
            self.m_xo2.add_nuclide('Rn220', 7.567048e-19)
            self.m_xo2.add_nuclide('Bi212', 4.926668e-17)
            self.m_xo2.add_nuclide('Pb208', 1.009835e-13)
            self.m_xo2.add_nuclide('Pb212', 5.195983e-16)
            self.m_xo2.add_nuclide('Tl208', 8.927651e-19)
            self.m_xo2.add_nuclide('O16',   6.650470e-01)
            self.m_xo2.add_nuclide('O17',   2.530000e-04)
            self.m_xo2.add_nuclide('O18',   1.367000e-03)
            self.m_xo2.add_nuclide('He4',   1.694535e-11)

        else:
            raise ValueError(f"Invalid fertile isotope: {self.fertile_isotope}. Must be 'U238' or 'Th232'.")

        # Add materials 
        self.materials = openmc.Materials([self.m_breeder, self.m_buff, self.m_PyC1, self.m_PyC2, self.m_SiC, self.m_grph, self.m_xo2]) # self.air, , self.breeder_xf4
