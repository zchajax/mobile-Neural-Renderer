#import <UIKit/UIKit.h>
#import <QuartzCore/CAMetalLayer.h>
#include "platform/ios_bridge.h"

@interface MNRMetalView : UIView
@end

@implementation MNRMetalView
+ (Class)layerClass {
    return [CAMetalLayer class];
}
@end

@interface MNRViewController : UIViewController {
    void *_renderer;
    CADisplayLink *_displayLink;
    CGPoint _lastPan;
    CGFloat _lastPinchScale;
}
@end

@implementation MNRViewController

- (void)loadView {
    self.view = [[MNRMetalView alloc] initWithFrame:[[UIScreen mainScreen] bounds]];
    self.view.contentScaleFactor = [[UIScreen mainScreen] nativeScale];
}

- (void)viewDidLoad {
    [super viewDidLoad];

    CAMetalLayer *metalLayer = (CAMetalLayer *)self.view.layer;
    CGFloat scale = self.view.contentScaleFactor;
    uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
    uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
    metalLayer.drawableSize = CGSizeMake(width, height);

    NSString *resPath = [[NSBundle mainBundle] resourcePath];
    NSString *docPath = [NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES) firstObject];

    _renderer = mnr_ios_create((__bridge void *)metalLayer, width, height,
                               [resPath UTF8String], [docPath UTF8String]);

    UIPanGestureRecognizer *pan = [[UIPanGestureRecognizer alloc] initWithTarget:self action:@selector(onPan:)];
    [self.view addGestureRecognizer:pan];

    UIPinchGestureRecognizer *pinch = [[UIPinchGestureRecognizer alloc] initWithTarget:self action:@selector(onPinch:)];
    [self.view addGestureRecognizer:pinch];

    _displayLink = [CADisplayLink displayLinkWithTarget:self selector:@selector(onFrame:)];
    [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSDefaultRunLoopMode];
}

- (void)viewDidLayoutSubviews {
    [super viewDidLayoutSubviews];
    if (_renderer) {
        CGFloat scale = self.view.contentScaleFactor;
        uint32_t width = (uint32_t)(self.view.bounds.size.width * scale);
        uint32_t height = (uint32_t)(self.view.bounds.size.height * scale);
        ((CAMetalLayer *)self.view.layer).drawableSize = CGSizeMake(width, height);
        mnr_ios_resize(_renderer, width, height);
    }
}

- (void)onFrame:(CADisplayLink *)link {
    if (_renderer) {
        mnr_ios_render_frame(_renderer);
    }
}

- (void)onPan:(UIPanGestureRecognizer *)gr {
    CGPoint pt = [gr locationInView:self.view];
    if (gr.state == UIGestureRecognizerStateBegan) {
        _lastPan = pt;
    } else if (gr.state == UIGestureRecognizerStateChanged && _renderer) {
        float dx = (float)(pt.x - _lastPan.x);
        float dy = (float)(pt.y - _lastPan.y);
        _lastPan = pt;
        mnr_ios_touch_orbit(_renderer, -dx * 0.3f, dy * 0.3f);
    }
}

- (void)onPinch:(UIPinchGestureRecognizer *)gr {
    if (gr.state == UIGestureRecognizerStateBegan) {
        _lastPinchScale = gr.scale;
    } else if (gr.state == UIGestureRecognizerStateChanged && _renderer) {
        float delta = (float)(gr.scale - _lastPinchScale) * 4.0f;
        _lastPinchScale = gr.scale;
        mnr_ios_touch_zoom(_renderer, delta);
    }
}

- (void)dealloc {
    [_displayLink invalidate];
    if (_renderer) {
        mnr_ios_destroy(_renderer);
        _renderer = nullptr;
    }
}

@end
