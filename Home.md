Welcome to the Opencv_warp_perspective wiki!

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <math.h>
#include <opencv2/opencv.hpp>
//#include "opencv2/xfeatures2d.hpp"
#include "opencv2/features2d.hpp"

using namespace std;
using namespace cv;
//using namespace cv::xfeatures2d;

const int MAX_FEATURES = 500;
const float GOOD_MATCH_PERCENT = 0.15f;


static double rad2Deg(double rad) { return rad * (180 / CV_PI); }//Convert radians to degrees
static double deg2Rad(double deg) { return deg * (CV_PI / 180); }//Convert degrees to radians

vector<double> p, p_cur;

void homography_opencv(Mat& im1, Mat& im2, Mat& h)
{
    // Convert images to grayscale
    Mat im1Gray, im2Gray;
    cvtColor(im1, im1Gray, cv::COLOR_BGR2GRAY);
    cvtColor(im2, im2Gray, cv::COLOR_BGR2GRAY);

    // Variables to store keypoints and descriptors
    std::vector<KeyPoint> keypoints1, keypoints2;
    Mat descriptors1, descriptors2;

    // Detect ORB features and compute descriptors.
    Ptr<Feature2D> orb = ORB::create(MAX_FEATURES);
    orb->detectAndCompute(im1Gray, Mat(), keypoints1, descriptors1);
    orb->detectAndCompute(im2Gray, Mat(), keypoints2, descriptors2);

    // Match features.
    std::vector<DMatch> matches;
    Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create("BruteForce-Hamming");
    matcher->match(descriptors1, descriptors2, matches, Mat());

    // Sort matches by score
    std::sort(matches.begin(), matches.end());

    // Remove not so good matches
    const int numGoodMatches = matches.size() * GOOD_MATCH_PERCENT;
    matches.erase(matches.begin() + numGoodMatches, matches.end());

    // Draw top matches
    Mat imMatches;
    drawMatches(im1, keypoints1, im2, keypoints2, matches, imMatches);
    imwrite("matches.jpg", imMatches);

    // Extract location of good matches
    std::vector<Point2f> points1, points2;

    for (size_t i = 0; i < matches.size(); i++)
    {
        points1.push_back(keypoints1[matches[i].queryIdx].pt);
        points2.push_back(keypoints2[matches[i].trainIdx].pt);
    }

    // Find homography
    h = findHomography(points1, points2, RANSAC);

}

void warpMatrix(Size   sz,
    double fovy,
    Mat& WRT,
    Mat& H,
    vector<Point2f>* corners) {

    //Transform 4x4 points
    double ptsIn[4 * 3];
    double ptsOut[4 * 3];
    double halfW = sz.width / 2, halfH = sz.height / 2;

    //double f = 25.78;
    double f = sz.width / (2 * tan(deg2Rad(80) / 2.0));

    ptsIn[0] = (halfW - 50) / f; ptsIn[1] = (halfH - 50) / f;
    ptsIn[3] = (halfW - 50) / f; ptsIn[4] = (halfH + 50) / f;
    ptsIn[6] = (halfW + 50) / f; ptsIn[7] = (halfH + 50) / f;
    ptsIn[9] = (halfW + 50) / f; ptsIn[10] = (halfH - 50) / f;
    ptsIn[2] = ptsIn[5] = ptsIn[8] = ptsIn[11] = 1;//Set Z component to zero for all 4 components

    //Mat A1 = (Mat_<double>(3, 3) << 1 / f, 0, 0, 0, 1 / f, 0, 0, 0, 1, 0, 0, 0);

    Mat ptsInMat(1, 4, CV_64FC3, ptsIn);
    Mat ptsOutMat(1, 4, CV_64FC3, ptsOut);

    cout << "input warp mat " << WRT << endl;
    cout << "input pts " << ptsInMat << endl;

    perspectiveTransform(ptsInMat, ptsOutMat, WRT);//Transform points

    cout << "output pts " << ptsOutMat << endl;

    //Get 3x3 transform and warp image
    Point2f ptsInPt2f[4];
    Point2f ptsOutPt2f[4];

    for (int i = 0; i < 4; i++) {
        Point2f ptIn(f * ptsIn[i * 3 + 0], f * ptsIn[i * 3 + 1]);
        Point2f ptOut(f * ptsOut[i * 3 + 0], f * ptsOut[i * 3 + 1]);
        ptsInPt2f[i] = ptIn;
        ptsOutPt2f[i] = ptOut;
    }

    cout << ptsInPt2f[0] << " " << ptsOutPt2f[0] << endl;
    cout << ptsInPt2f[1] << " " << ptsOutPt2f[1] << endl;
    cout << ptsInPt2f[2] << " " << ptsOutPt2f[2] << endl;
    cout << ptsInPt2f[3] << " " << ptsOutPt2f[3] << endl;

    H = getPerspectiveTransform(ptsInPt2f, ptsOutPt2f);

    //Load corners vector
    if (corners) {
        corners->clear();
        corners->push_back(ptsOutPt2f[0]);//Push Top Left corner
        corners->push_back(ptsOutPt2f[1]);//Push Top Right corner
        corners->push_back(ptsOutPt2f[2]);//Push Bottom Right corner
        corners->push_back(ptsOutPt2f[3]);//Push Bottom Left corner
    }
}

void warpImage(const Mat& src,
    double    theta,
    double    phi,
    double    gamma,
    double    scale,
    double    fovy,
    Mat& dst,
    Mat& H,
    vector<Point2f>& corners) {

    //double f = 25.78;
    double f = src.size().width / (2 * tan(deg2Rad(80) / 2.0));


    Mat R1 = (Mat_<double>(3, 3) << 1 - 2 * p[5] * p[5] - 2 * p[6] * p[6], 2 * p[4] * p[5] - 2 * p[6] * p[3], 2 * p[4] * p[6] + 2 * p[5] * p[3],
        2 * p[4] * p[5] + 2 * p[6] * p[3], 1 - 2 * p[4] * p[4] - 2 * p[6] * p[6], 2 * p[5] * p[6] - 2 * p[4] * p[3], 2 * p[4] * p[6] - 2 * p[5] * p[3],
        2 * p[5] * p[6] + 2 * p[4] * p[3], 1 - 2 * p[4] * p[4] - 2 * p[5] * p[5]);

    Mat R2 = (Mat_<double>(3, 3) <<
        1 - 2 * p_cur[5] * p_cur[5] - 2 * p_cur[6] * p_cur[6], 2 * p_cur[4] * p_cur[5] - 2 * p_cur[6] * p_cur[3], 2 * p_cur[4] * p_cur[6] + 2 * p_cur[5] * p_cur[3],
        2 * p_cur[4] * p_cur[5] + 2 * p_cur[6] * p_cur[3], 1 - 2 * p_cur[4] * p_cur[4] - 2 * p_cur[6] * p_cur[6], 2 * p_cur[5] * p_cur[6] - 2 * p_cur[4] * p_cur[3], 2 * p_cur[4] * p_cur[6] - 2 * p_cur[5] * p_cur[3],
        2 * p_cur[5] * p_cur[6] + 2 * p_cur[4] * p_cur[3], 1 - 2 * p_cur[4] * p_cur[4] - 2 * p_cur[5] * p_cur[5]);

    Mat C1 = (Mat_<double>(3, 1) << p[0], p[1], p[2]);

    Mat C2 = (Mat_<double>(3, 1) << p_cur[0], p_cur[1], p_cur[2]);



    Mat WR = (R1 * R2.inv());
    Mat WT = R1 * (C2 - C1);


    Mat WRT = (Mat_<double>(4, 4) << WR.at<double>(0, 0), WR.at<double>(0, 1), WR.at<double>(0, 2), WT.at<double>(0, 0),
        WR.at<double>(1, 0), WR.at<double>(1, 1), WR.at<double>(1, 2), WT.at<double>(1, 0),
        WR.at<double>(2, 0), WR.at<double>(2, 1), WR.at<double>(2, 2), WT.at<double>(2, 0),
        0, 0, 0, 1);

    cout << "WR " << WR << endl;
    cout << "WT " << WT << endl;


    double w = src.size().width;
    double h = src.size().height;

    Mat A1 = (Mat_<double>(4, 3) <<
        1 / f, 0, -w / (2 * f),
        0, 1 / f, -h / (2 * f),
        0, 0, 1,
        0, 0, 0);

    Mat A2 = (Mat_<double>(3, 4) <<
        f, 0, w / 2, 0,
        0, f, h / 2, 0,
        0, 0, 1, 0);

    Mat trans = A2 * WRT * A1;

    cout << "A1 " << A1;
    cout << "A2 " << A2;
    cout << "trans " << trans;


    warpPerspective(src, dst, trans, src.size());//Do actual image warp

}

#define MAX_BUF 1000

int main(void) {
    int c = 0;
    Mat disp, warp;
    vector<Point2f> corners;
    VideoCapture cap("clip.mp4");

    if (!cap.isOpened()) {
        return -1;
    }

    int pose_frame_num = 14;
    char buffer[MAX_BUF] = "NULL";
    int index = 0;

    /* read pose info */

    FILE* pose = fopen("pose.txt", "r");

    for (int i = 0; i < (2 * (pose_frame_num - 1)); i++) // Verify < or <= in condition
        fgets(buffer, MAX_BUF - 1, pose); // Moves to desired pose data (skips previous frame data)

    // previous frame
    fgets(buffer, MAX_BUF - 1, pose); // left previous frame pose data
    cout << buffer << endl;
    char* token = strtok(buffer, "	");
    while (token != NULL) {
        char* ptr;
        p.push_back(strtod(token, &ptr));
        token = strtok(NULL, "	");
    }
    fgets(buffer, MAX_BUF - 1, pose); // right previous frame pose data

    // current frame
    index = 0;
    fgets(buffer, MAX_BUF - 1, pose); // current frame left pose data
    token = strtok(buffer, "	");
    while (token != NULL) {
        char* pt1;
        p_cur.push_back(strtod(token, &pt1));
        token = strtok(NULL, "	");
    }

    /* Read image data */

    Mat imReference, im;

    for (int frmNum = 0; frmNum < (pose_frame_num - 1); frmNum++)
    {
        cap >> im;
        cout << " frm num " << frmNum << endl;
    }

    // previous frame 
    cap >> im;
    // current frame
    cap >> imReference;

    /* Find actual homography */
    Mat actualH;
    homography_opencv(im, imReference, actualH);
    cout << "actual H " << actualH << endl;

    /* warp the previous image */
    warpImage(im, 5, 0, 0, 1, 80, disp, warp, corners);

    addWeighted(imReference, 0.5, disp, 0.5, 0.0, disp);

    string outFilename("aligned.jpg");
    cout << "Saving aligned image : " << outFilename << endl;
    imwrite(outFilename, disp);
}
