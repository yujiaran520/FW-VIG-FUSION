#include "structureless_internal.h"

namespace structureless {
double columnCondition(Eigen::MatrixXd a) {
    if(a.rows()<a.cols() || !a.allFinite() || a.cols()==0)return 0.;
    for(int j=0;j<a.cols();++j) {
        const double norm=a.col(j).norm();if(norm<1e-12)return 0.;a.col(j)/=norm;
    }
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(a);const auto s=svd.singularValues();
    return s[s.size()-1]/s[0];
}
}
