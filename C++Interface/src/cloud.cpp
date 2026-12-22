#include "spatial.h"
#include <pcl/io/ply_io.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/statistical_outlier_removal.h>
#include <windows.h>
#include <iostream>
#include <map>

using Point = pcl::PointXYZRGB;
using Points = pcl::PointCloud<Point>;

// PCL 1.14 uses narrow filenames on Windows. Fall back to a temporary ASCII path.
static void load(const fs::path &path, Points &points) {
    if (!fs::is_regular_file(path))
        throw std::runtime_error("Missing input PLY");
    auto name = path.u8string();
    if (name.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./\\: -") ==
        std::string::npos) {
        if (pcl::io::loadPLYFile(name, points) < 0)
            throw std::runtime_error("PCL could not read PLY");
        return;
    }
    char folder[MAX_PATH], file[MAX_PATH];
    if (!GetTempPathA(MAX_PATH, folder) || !GetTempFileNameA(folder, "ply", 0, file))
        throw std::runtime_error("Cannot stage Unicode PLY");
    struct Cleanup {
        const char *file;
        ~Cleanup() { DeleteFileA(file); }
    } cleanup{file};
    fs::copy_file(path, fs::path(file), fs::copy_options::overwrite_existing);
    if (pcl::io::loadPLYFile(file, points) < 0)
        throw std::runtime_error("PCL could not read Unicode PLY");
}

Cloud read_cloud(const fs::path &path, bool cleanup) {
    auto points = pcl::make_shared<Points>();
    load(path, *points);
    if (points->empty())
        throw std::runtime_error("Empty PLY");
    points->is_dense = false;
    pcl::Indices ids;
    pcl::removeNaNFromPointCloud(*points, *points, ids);
    std::cerr << "PCL points: " << points->size() << std::endl;
    constexpr float step = .025f;
    if (cleanup && points->size() > 16) {
        pcl::VoxelGrid<Point> voxel;
        voxel.setInputCloud(points);
        voxel.setLeafSize(step, step, step);
        auto reduced = pcl::make_shared<Points>();
        voxel.filter(*reduced);
        pcl::StatisticalOutlierRemoval<Point> sor;
        sor.setInputCloud(reduced);
        sor.setMeanK(14);
        sor.setStddevMulThresh(2.);
        sor.filter(*points);
    }
    if (points->empty())
        throw std::runtime_error("No valid points");
    Cloud cloud;
    cloud.origin.fill(std::numeric_limits<double>::infinity());
    for (const auto &p : *points)
        for (int d = 0; d < 3; ++d)
            cloud.origin[d] = std::min(cloud.origin[d], double(p.data[d]));

    std::map<Grid, std::vector<int>> groups;
    size_t largest = 0;
    for (int i = 0; i < int(points->size()); ++i) {
        Grid cell;
        for (int d = 0; d < 3; ++d)
            cell[d] = int(std::min(1279., ((*points)[i].data[d] - cloud.origin[d]) / .025));
        auto &group = groups[cell];
        group.push_back(i);
        largest = std::max(largest, group.size());
    }
    for (const auto &[cell, group] : groups) {
        const auto &p = (*points)[group[(largest / 2) % group.size()]];
        cloud.cells.push_back(cell);
        for (int d = 0; d < 3; ++d)
            cloud.features.push_back(float(p.data[d] - cloud.origin[d]));
        for (int color : {p.r, p.g, p.b})
            cloud.features.push_back(color / 127.5f - 1.f);
    }
    return cloud;
}
