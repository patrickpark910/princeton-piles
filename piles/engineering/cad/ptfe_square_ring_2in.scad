// Dimensions in millimeters. The square tube is open at both ends.
outer_width = 50.8;
height = 50.8;
wall = 1;

linear_extrude(height = height) {
    difference() {
        square(outer_width);
        translate([wall, wall])
            square(outer_width - 2 * wall);
    }
}
