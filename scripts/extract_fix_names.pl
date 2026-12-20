#!/usr/bin/perl
# Extract ZIP archives into data/raw/ (flat, no per-archive subfolders), fixing Cyrillic filenames.
# Zip entry names are stored as raw bytes in CP866 (no UTF-8 flag); we decode
# them to UTF-8 before writing to disk.
use strict;
use warnings;
use Encode qw(decode encode);
use IO::Uncompress::Unzip qw($UnzipError);
use File::Path qw(make_path);
use File::Basename qw(dirname);

my @zips = @ARGV;
die "usage: $0 archive.zip ...\n" unless @zips;

for my $zip (@zips) {
    my $outdir = "data/raw";
    make_path($outdir) unless -d $outdir;

    my $z = IO::Uncompress::Unzip->new($zip)
        or die "Cannot open $zip: $UnzipError\n";
    my $count = 0;
    STATUS:
    for (my $status = 1; $status > 0; $status = $z->nextStream()) {
        my $hdr = $z->getHeaderInfo();
        my $name_bytes = $hdr->{Name};           # raw bytes from zip
        # entry name encoding: try cp866
        my $name = decode('cp866', $name_bytes, Encode::FB_CROAK);
        $name =~ s{\\}{/}g;
        $name =~ s{^/}{};
        # strip leading archive-internal folder (first path component)
        my @parts = split m{/}, $name;
        shift @parts if @parts > 1 && $parts[0] !~ m{\.jpe?g$}i;
        $name = join('/', @parts);
        next STATUS if $name =~ m{/$};            # directory entry
        my $dest = "$outdir/$name";
        make_path(dirname($dest));
        open(my $out, '>:raw', encode('UTF-8', $dest)) or die "write $dest: $!";
        my $buf;
        while ($z->read($buf, 65536) > 0) { print $out $buf; }
        close($out);
        $count++;
        print "$name\n" if $count <= 3;
    }
    print "[$zip] extracted $count files -> $outdir\n";
}