// pybind11 bindings for Stereolabs' zed-open-capture (no CUDA / no pyzed).
//
// Surface: SensorCapture (IMU/mag/env/temp), VideoCapture (frames + controls),
// VideoParams, Frame, and all enums.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/numpy.h>

#include "defines.hpp"
#include "videocapture_def.hpp"
#include "videocapture.hpp"
#include "sensorcapture.hpp"

namespace py = pybind11;

// Convenience: turn a Frame's YUV422 buffer into a numpy view shape (H, W, 2).
// No copy: the array refers into Frame::data, which is owned by the C++ side.
// Caller must not keep the array past the next get_frame() call (the buffer is
// recycled). Documented in the Python-side wrapper.
static py::array yuv_view(const sl_oc::video::Frame& f) {
    if (!f.data || f.width == 0 || f.height == 0) {
        return py::array_t<uint8_t>();
    }
    // YUV422 side-by-side: 2 bytes per pixel, width pixels wide, height tall.
    py::capsule keepalive(f.data, [](void*) { /* owned by C++ */ });
    return py::array(
        py::buffer_info(
            f.data, sizeof(uint8_t),
            py::format_descriptor<uint8_t>::format(),
            3,
            { (py::ssize_t)f.height, (py::ssize_t)f.width, (py::ssize_t)f.channels },
            { (py::ssize_t)(f.width * f.channels), (py::ssize_t)f.channels, (py::ssize_t)1 }
        ),
        keepalive
    );
}

PYBIND11_MODULE(_native, m) {
    m.doc() = "Python bindings to Stereolabs zed-open-capture (CPU-only).";

    // ---- Enums ---------------------------------------------------------
    py::enum_<sl_oc::VERBOSITY>(m, "Verbosity")
        .value("NONE",    sl_oc::VERBOSITY::NONE)
        .value("ERROR",   sl_oc::VERBOSITY::ERROR)
        .value("WARNING", sl_oc::VERBOSITY::WARNING)
        .value("INFO",    sl_oc::VERBOSITY::INFO);

    py::enum_<sl_oc::video::RESOLUTION>(m, "Resolution")
        .value("HD2K",   sl_oc::video::RESOLUTION::HD2K)
        .value("HD1080", sl_oc::video::RESOLUTION::HD1080)
        .value("HD720",  sl_oc::video::RESOLUTION::HD720)
        .value("VGA",    sl_oc::video::RESOLUTION::VGA);

    py::enum_<sl_oc::video::FPS>(m, "FPS")
        .value("FPS_15",  sl_oc::video::FPS::FPS_15)
        .value("FPS_30",  sl_oc::video::FPS::FPS_30)
        .value("FPS_60",  sl_oc::video::FPS::FPS_60)
        .value("FPS_100", sl_oc::video::FPS::FPS_100);

    py::enum_<sl_oc::video::CAM_SENS_POS>(m, "CamSide")
        .value("LEFT",  sl_oc::video::CAM_SENS_POS::LEFT)
        .value("RIGHT", sl_oc::video::CAM_SENS_POS::RIGHT);

    py::enum_<sl_oc::sensors::data::Imu::ImuStatus>(m, "SampleStatus")
        .value("NOT_PRESENT", sl_oc::sensors::data::Imu::NOT_PRESENT)
        .value("OLD_VAL",     sl_oc::sensors::data::Imu::OLD_VAL)
        .value("NEW_VAL",     sl_oc::sensors::data::Imu::NEW_VAL);

    // ---- VideoParams ---------------------------------------------------
    py::class_<sl_oc::video::VideoParams>(m, "VideoParams")
        .def(py::init<>())
        .def_readwrite("resolution", &sl_oc::video::VideoParams::res)
        .def_readwrite("fps",        &sl_oc::video::VideoParams::fps)
        .def_property("verbose",
            [](const sl_oc::video::VideoParams& self){ return (sl_oc::VERBOSITY)self.verbose; },
            [](sl_oc::video::VideoParams& self, sl_oc::VERBOSITY v){ self.verbose = (int)v; })
        .def("__repr__", [](const sl_oc::video::VideoParams& p){
            return "<VideoParams res=" + std::to_string((int)p.res) +
                   " fps=" + std::to_string((int)p.fps) + ">";
        });

    // ---- Data structs --------------------------------------------------
    py::class_<sl_oc::sensors::data::Imu>(m, "ImuSample")
        .def_readonly("valid",     &sl_oc::sensors::data::Imu::valid)
        .def_readonly("timestamp", &sl_oc::sensors::data::Imu::timestamp)
        .def_readonly("ax",        &sl_oc::sensors::data::Imu::aX)
        .def_readonly("ay",        &sl_oc::sensors::data::Imu::aY)
        .def_readonly("az",        &sl_oc::sensors::data::Imu::aZ)
        .def_readonly("gx",        &sl_oc::sensors::data::Imu::gX)
        .def_readonly("gy",        &sl_oc::sensors::data::Imu::gY)
        .def_readonly("gz",        &sl_oc::sensors::data::Imu::gZ)
        .def_readonly("temp",      &sl_oc::sensors::data::Imu::temp)
        .def_readonly("sync",      &sl_oc::sensors::data::Imu::sync);

    py::class_<sl_oc::sensors::data::Magnetometer>(m, "MagSample")
        .def_readonly("valid",     &sl_oc::sensors::data::Magnetometer::valid)
        .def_readonly("timestamp", &sl_oc::sensors::data::Magnetometer::timestamp)
        .def_readonly("mx",        &sl_oc::sensors::data::Magnetometer::mX)
        .def_readonly("my",        &sl_oc::sensors::data::Magnetometer::mY)
        .def_readonly("mz",        &sl_oc::sensors::data::Magnetometer::mZ);

    py::class_<sl_oc::sensors::data::Environment>(m, "EnvSample")
        .def_readonly("valid",     &sl_oc::sensors::data::Environment::valid)
        .def_readonly("timestamp", &sl_oc::sensors::data::Environment::timestamp)
        .def_readonly("temp",      &sl_oc::sensors::data::Environment::temp)
        .def_readonly("pressure",  &sl_oc::sensors::data::Environment::press)
        .def_readonly("humidity",  &sl_oc::sensors::data::Environment::humid);

    py::class_<sl_oc::sensors::data::Temperature>(m, "TempSample")
        .def_readonly("valid",      &sl_oc::sensors::data::Temperature::valid)
        .def_readonly("timestamp",  &sl_oc::sensors::data::Temperature::timestamp)
        .def_readonly("temp_left",  &sl_oc::sensors::data::Temperature::temp_left)
        .def_readonly("temp_right", &sl_oc::sensors::data::Temperature::temp_right);

    py::class_<sl_oc::video::Frame>(m, "Frame")
        .def_readonly("frame_id",  &sl_oc::video::Frame::frame_id)
        .def_readonly("timestamp", &sl_oc::video::Frame::timestamp)
        .def_readonly("width",     &sl_oc::video::Frame::width)
        .def_readonly("height",    &sl_oc::video::Frame::height)
        .def_readonly("channels",  &sl_oc::video::Frame::channels)
        .def_property_readonly("data", [](const sl_oc::video::Frame& f){ return yuv_view(f); },
            "Numpy view (H, W, channels) into the YUV422 buffer. Not a copy; "
            "valid only until the next get_frame() call.");

    // ---- SensorCapture -------------------------------------------------
    using SC = sl_oc::sensors::SensorCapture;
    py::class_<SC>(m, "SensorCapture")
        .def(py::init<sl_oc::VERBOSITY>(), py::arg("verbose") = sl_oc::VERBOSITY::ERROR)
        .def("device_list", &SC::getDeviceList, py::arg("refresh") = false,
             py::call_guard<py::gil_scoped_release>())
        .def("initialize",  &SC::initializeSensors, py::arg("sn") = -1,
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("serial_number", &SC::getSerialNumber)
        .def_property_readonly("firmware_version", [](SC& self){
            uint16_t major = 0, minor = 0;
            self.getFirmwareVersion(major, minor);
            return py::make_tuple(major, minor);
        })
        .def("get_imu", &SC::getLastIMUData,
             py::arg("timeout_us") = 1500,
             py::return_value_policy::copy,
             py::call_guard<py::gil_scoped_release>())
        .def("get_magnetometer", &SC::getLastMagnetometerData,
             py::arg("timeout_us") = 100,
             py::return_value_policy::copy,
             py::call_guard<py::gil_scoped_release>())
        .def("get_environment", &SC::getLastEnvironmentData,
             py::arg("timeout_us") = 100,
             py::return_value_policy::copy,
             py::call_guard<py::gil_scoped_release>())
        .def("get_camera_temperature", &SC::getLastCameraTemperatureData,
             py::arg("timeout_us") = 100,
             py::return_value_policy::copy,
             py::call_guard<py::gil_scoped_release>())
        .def_static("reset_sensor_module", &SC::resetSensorModule,
                    py::arg("serial_number") = 0)
        .def_static("reset_video_module", &SC::resetVideoModule,
                    py::arg("serial_number") = 0);

    // ---- VideoCapture --------------------------------------------------
    using VC = sl_oc::video::VideoCapture;
    auto vc = py::class_<VC>(m, "VideoCapture")
        .def(py::init<sl_oc::video::VideoParams>(),
             py::arg("params") = sl_oc::video::VideoParams())
        .def("initialize", &VC::initializeVideo, py::arg("dev_id") = -1,
             py::call_guard<py::gil_scoped_release>())
        .def("get_frame", &VC::getLastFrame,
             py::arg("timeout_ms") = 100,
             py::return_value_policy::reference_internal,
             py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("frame_size", [](VC& self){
            int w = 0, h = 0;
            self.getFrameSize(w, h);
            return py::make_tuple(w, h);
        })
        .def_property_readonly("serial_number", &VC::getSerialNumber)
        .def_property_readonly("device_name", &VC::getDeviceName)
        .def_property_readonly("device_id", &VC::getDeviceId);

    // Image controls (uniform set/get/reset pattern, expressed as properties
    // where it reads naturally, methods where parameters force it).
    auto bound_get_int = [](VC& self, int (VC::*g)()) { return (self.*g)(); };
    (void)bound_get_int;

    vc.def("set_brightness", &VC::setBrightness, py::arg("brightness"))
      .def("get_brightness", &VC::getBrightness)
      .def("reset_brightness", &VC::resetBrightness)
      .def("set_sharpness", &VC::setSharpness, py::arg("sharpness"))
      .def("get_sharpness", &VC::getSharpness)
      .def("reset_sharpness", &VC::resetSharpness)
      .def("set_contrast", &VC::setContrast, py::arg("contrast"))
      .def("get_contrast", &VC::getContrast)
      .def("reset_contrast", &VC::resetContrast)
      .def("set_hue", &VC::setHue, py::arg("hue"))
      .def("get_hue", &VC::getHue)
      .def("reset_hue", &VC::resetHue)
      .def("set_saturation", &VC::setSaturation, py::arg("saturation"))
      .def("get_saturation", &VC::getSaturation)
      .def("reset_saturation", &VC::resetSaturation)
      .def("set_gamma", &VC::setGamma, py::arg("gamma"))
      .def("get_gamma", &VC::getGamma)
      .def("reset_gamma", &VC::resetGamma)
      .def("set_white_balance", &VC::setWhiteBalance, py::arg("white_balance"))
      .def("get_white_balance", &VC::getWhiteBalance)
      .def("set_auto_white_balance", &VC::setAutoWhiteBalance, py::arg("enable"))
      .def("get_auto_white_balance", &VC::getAutoWhiteBalance)
      .def("reset_auto_white_balance", &VC::resetAutoWhiteBalance)
      .def("set_aec_agc", &VC::setAECAGC, py::arg("enable"))
      .def("get_aec_agc", &VC::getAECAGC)
      .def("reset_aec_agc", &VC::resetAECAGC)
      .def("set_gain", &VC::setGain, py::arg("side"), py::arg("gain"))
      .def("get_gain", &VC::getGain, py::arg("side"))
      .def("set_exposure", &VC::setExposure, py::arg("side"), py::arg("exposure"))
      .def("get_exposure", &VC::getExposure, py::arg("side"))
      .def("set_led", &VC::setLEDstatus, py::arg("on"))
      .def("get_led", [](VC& self){
          bool status = false;
          self.getLEDstatus(&status);
          return status;
      })
      .def("toggle_led", [](VC& self){
          bool status = false;
          self.toggleLED(&status);
          return status;
      });

    // Optional sync: ties IMU timestamps to frame timestamps.
    vc.def("enable_sensor_sync", &VC::enableSensorSync,
           py::arg("sensors") = static_cast<sl_oc::sensors::SensorCapture*>(nullptr),
           py::keep_alive<1, 2>());
}
