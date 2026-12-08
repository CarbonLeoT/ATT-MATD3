#include <atomic>
#include <mutex>
#include <string>

#include <gazebo/common/Time.hh>
#include <gazebo/gazebo_client.hh>
#include <gazebo/msgs/world_control.pb.h>
#include <gazebo/transport/Node.hh>
#include <gazebo/transport/Publisher.hh>

namespace
{
std::mutex g_mutex;
std::atomic<bool> g_initialized{false};
gazebo::transport::NodePtr g_node;
gazebo::transport::PublisherPtr g_world_control_pub;
}  // namespace

extern "C" {

int gz_stepper_init()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_initialized.load()) {
    return 0;
  }

  int argc = 0;
  char ** argv = nullptr;
  if (!gazebo::client::setup(argc, argv)) {
    return -1;
  }

  g_node.reset(new gazebo::transport::Node());
  if (!g_node->TryInit(gazebo::common::Time(5, 0))) {
    g_node->Init("default");
  }

  g_world_control_pub = g_node->Advertise<gazebo::msgs::WorldControl>(
    "~/world_control");
  if (!g_world_control_pub) {
    g_node.reset();
    gazebo::client::shutdown();
    return -2;
  }

  if (!g_world_control_pub->WaitForConnection(gazebo::common::Time(10, 0))) {
    g_world_control_pub.reset();
    g_node.reset();
    gazebo::client::shutdown();
    return -3;
  }

  g_initialized.store(true);
  return 0;
}

int gz_stepper_pause(int paused)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_initialized.load() || !g_world_control_pub) {
    return -1;
  }
  gazebo::msgs::WorldControl msg;
  msg.set_pause(paused != 0);
  g_world_control_pub->Publish(msg, true);
  return 0;
}

int gz_stepper_multi_step(unsigned int steps)
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_initialized.load() || !g_world_control_pub) {
    return -1;
  }
  if (steps == 0) {
    return 0;
  }
  gazebo::msgs::WorldControl msg;
  msg.set_multi_step(steps);
  g_world_control_pub->Publish(msg, true);
  return 0;
}

void gz_stepper_shutdown()
{
  std::lock_guard<std::mutex> lock(g_mutex);
  if (!g_initialized.load()) {
    return;
  }
  g_world_control_pub.reset();
  if (g_node) {
    g_node->Fini();
    g_node.reset();
  }
  gazebo::client::shutdown();
  g_initialized.store(false);
}

}  // extern "C"
