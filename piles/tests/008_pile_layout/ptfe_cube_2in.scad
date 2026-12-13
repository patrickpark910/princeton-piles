// Dimensions in millimeters. Print with the open side facing up.
edge = 50.8;
wall = 1.2;
base = 1.2;

difference() {
    cube(edge);
    translate([wall, wall, base])
        cube([edge - 2 * wall, edge - 2 * wall, edge]);
}
